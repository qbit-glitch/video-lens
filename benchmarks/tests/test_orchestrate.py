"""Tests for the orchestrator (fake runs, fake clock: nothing really waits)."""
from __future__ import annotations

import json
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from benchmarks.vmme.data import Question
from benchmarks.vmme.orchestrate import RunSummary, run_all
from benchmarks.vmme.runner import ARMS, RunConfig, RunResult, RunSpec
from benchmarks.vmme.schedule import make_schedule
from benchmarks.vmme.store import ResultStore

EPOCH = 1_000_000.0


class FakeTime:
    """A shared fake clock: sleeping moves it forward; nothing really waits."""

    def __init__(self) -> None:
        self.t = 0.0
        self.lock = threading.Lock()

    def clock(self) -> float:
        with self.lock:
            return self.t

    def now(self) -> float:
        return EPOCH + self.clock()

    def sleep(self, seconds: float) -> None:
        with self.lock:
            self.t += max(seconds, 0.001)

    def advance(self, seconds: float) -> None:
        with self.lock:
            self.t += seconds


def questions(n: int) -> list[Question]:
    return [Question(f"{i:03d}-1", f"{i:03d}", "y", "T", "Q?", ("A. a", "B. b"), "A")
            for i in range(n)]


def result(spec: RunSpec, attempt: int = 1, **kw: Any) -> RunResult:
    base: dict[str, Any] = dict(
        question_id=spec.question.question_id, arm=spec.arm, text="A", letter="A", valid=True,
        correct=True, turns=1, seconds=1.0, input_tokens=1, output_tokens=1,
        cache_read_tokens=0, cache_write_tokens=0, cost_list_usd=None, isolation_problems=(),
        error=None, limit_reset=None, attempt=attempt, finished_at=1.0)
    base.update(kw)
    return RunResult(**base)


@pytest.fixture
def cfg(tmp_path: Path) -> RunConfig:
    return RunConfig("claude", "m", None, 10, "s", tmp_path, tmp_path / "bench")


@pytest.fixture
def clock() -> FakeTime:
    return FakeTime()


def go(schedule: Any, cfg: RunConfig, store: ResultStore, clock: FakeTime, run_fn: Any,
       **kw: Any) -> RunSummary:
    params: dict[str, Any] = dict(workers=1, wall_clock_s=10_000.0, run_fn=run_fn,
                                  sleep=clock.sleep, clock=clock.clock, now=clock.now,
                                  poll=lambda _s: time.sleep(0.002))
    params.update(kw)
    return run_all(schedule, {}, cfg, store, **params)


def test_completed_pairs_are_skipped(cfg: RunConfig, clock: FakeTime, tmp_path: Path) -> None:
    store = ResultStore(tmp_path / "r.jsonl")
    qs = questions(3)
    first = RunSpec(qs[0], "blind", None)
    store.append(result(first))
    calls: list[tuple[str, str]] = []

    def run_fn(spec: RunSpec, c: RunConfig, attempt: int = 1) -> RunResult:
        calls.append((spec.question.question_id, spec.arm))
        return result(spec, attempt)

    summary = go(make_schedule(qs, ARMS, 1), cfg, store, clock, run_fn)
    assert (qs[0].question_id, "blind") not in calls and len(calls) == 11
    assert (summary.done, summary.skipped, summary.failed) == (11, 1, 0)
    assert summary.stopped_reason == "finished"


def test_no_pair_is_run_twice_under_concurrency(cfg: RunConfig, clock: FakeTime,
                                                tmp_path: Path) -> None:
    seen: Counter[tuple[str, str]] = Counter()
    lock = threading.Lock()

    def run_fn(spec: RunSpec, c: RunConfig, attempt: int = 1) -> RunResult:
        with lock:
            seen[(spec.question.question_id, spec.arm)] += 1
        return result(spec, attempt)

    store = ResultStore(tmp_path / "r.jsonl")
    summary = go(make_schedule(questions(12), ARMS, 2), cfg, store, clock, run_fn, workers=4)
    assert summary.done == 48 and set(seen.values()) == {1} and len(store.completed()) == 48


def test_limit_pauses_all_workers_then_resumes_and_retries(cfg: RunConfig, clock: FakeTime,
                                                           tmp_path: Path) -> None:
    store = ResultStore(tmp_path / "r.jsonl")
    reset = EPOCH + 500.0
    state = {"hit": False}
    started: list[tuple[float, str, str]] = []
    lock = threading.Lock()

    def run_fn(spec: RunSpec, c: RunConfig, attempt: int = 1) -> RunResult:
        with lock:
            started.append((clock.now(), spec.question.question_id, spec.arm))
            first = not state["hit"] and spec.question.question_id == "001-1"
            if first:
                state["hit"] = True
        if first:
            return result(spec, attempt, error="usage limit reached", limit_reset=reset,
                          letter=None, valid=False, correct=False)
        return result(spec, attempt)

    summary = go(make_schedule(questions(3), ARMS, 3), cfg, store, clock, run_fn, workers=2)
    assert summary.done == 12 and summary.failed == 0 and summary.paused_seconds >= 400
    hit_at = next(t for t, q, _ in started if q == "001-1")
    assert all(t >= reset for t, _, _ in started if t > hit_at + 1e-6 and not (t == hit_at))
    assert len(store.completed()) == 12
    assert store.attempts("001-1", next(a for q, a in store.completed() if q == "001-1")) >= 1


def test_high_window_utilization_pauses_before_the_wall(cfg: RunConfig, clock: FakeTime,
                                                        tmp_path: Path) -> None:
    store = ResultStore(tmp_path / "r.jsonl")
    reset = EPOCH + 900.0
    starts: list[float] = []

    def run_fn(spec: RunSpec, c: RunConfig, attempt: int = 1) -> RunResult:
        starts.append(clock.now())
        hot = len(starts) == 2
        return result(spec, attempt, five_hour_utilization=0.99 if hot else 0.5,
                      five_hour_resets_at=reset)

    summary = go(make_schedule(questions(2), ARMS, 1), cfg, store, clock, run_fn)
    assert summary.done == 8 and summary.paused_seconds >= 800
    assert all(t >= reset for t in starts[2:])


def test_isolation_failures_are_retried_then_given_up_after_max_attempts(
    cfg: RunConfig, clock: FakeTime, tmp_path: Path
) -> None:
    store = ResultStore(tmp_path / "r.jsonl")
    tries: Counter[tuple[str, str]] = Counter()

    def run_fn(spec: RunSpec, c: RunConfig, attempt: int = 1) -> RunResult:
        key = (spec.question.question_id, spec.arm)
        tries[key] += 1
        if key == ("000-1", "uniform"):
            return result(spec, attempt, isolation_problems=("unexpected tools: Bash",),
                          letter=None, valid=False, correct=False)
        return result(spec, attempt)

    summary = go(make_schedule(questions(2), ARMS, 1), cfg, store, clock, run_fn, max_attempts=3)
    assert tries[("000-1", "uniform")] == 3 and summary.failed == 1 and summary.done == 7
    assert ("000-1", "uniform") not in store.completed()


def test_infrastructure_errors_are_retried_and_can_succeed(cfg: RunConfig, clock: FakeTime,
                                                           tmp_path: Path) -> None:
    store = ResultStore(tmp_path / "r.jsonl")
    n = {"calls": 0}

    def run_fn(spec: RunSpec, c: RunConfig, attempt: int = 1) -> RunResult:
        n["calls"] += 1
        if n["calls"] == 1:
            return result(spec, attempt, error="timed out after 10s", letter=None, valid=False,
                          correct=False)
        return result(spec, attempt)

    summary = go(make_schedule(questions(1), ARMS, 1), cfg, store, clock, run_fn)
    assert (summary.done, summary.failed) == (4, 0) and n["calls"] == 5


def test_no_new_questions_start_after_the_wall_clock_and_started_ones_finish(
    cfg: RunConfig, clock: FakeTime, tmp_path: Path
) -> None:
    store = ResultStore(tmp_path / "r.jsonl")

    def run_fn(spec: RunSpec, c: RunConfig, attempt: int = 1) -> RunResult:
        clock.advance(100.0)
        return result(spec, attempt)

    summary = go(make_schedule(questions(6), ARMS, 1), cfg, store, clock, run_fn,
                 wall_clock_s=250.0, grace_s=600.0)
    assert summary.stopped_reason == "wall_clock"
    by_question = Counter(r.question_id for r in store.load())
    assert set(by_question.values()) == {4}  # only whole questions: paired data for a prefix
    assert 1 <= len(by_question) < 6


def test_stopping_midway_never_leaves_a_half_finished_question(cfg: RunConfig, clock: FakeTime,
                                                              tmp_path: Path) -> None:
    store = ResultStore(tmp_path / "r.jsonl")

    def run_fn(spec: RunSpec, c: RunConfig, attempt: int = 1) -> RunResult:
        clock.advance(70.0)
        return result(spec, attempt)

    go(make_schedule(questions(10), ARMS, 5), cfg, store, clock, run_fn, workers=3,
       wall_clock_s=500.0)
    counts = Counter(r.question_id for r in store.load())
    assert counts and set(counts.values()) == {4}


def test_progress_file_reflects_counts(cfg: RunConfig, clock: FakeTime, tmp_path: Path) -> None:
    store = ResultStore(tmp_path / "r.jsonl")
    progress = tmp_path / "progress.json"

    def run_fn(spec: RunSpec, c: RunConfig, attempt: int = 1) -> RunResult:
        return result(spec, attempt, five_hour_utilization=0.6)

    go(make_schedule(questions(2), ARMS, 1), cfg, store, clock, run_fn, progress_path=progress)
    data = json.loads(progress.read_text())
    assert data["total"] == 8 and data["done"] == 8 and data["failed"] == 0
    assert data["five_hour_utilization"] == 0.6 and data["stopped_reason"] == "finished"


def test_keyboard_interrupt_flushes_and_reports_interrupted(cfg: RunConfig, clock: FakeTime,
                                                            tmp_path: Path) -> None:
    store = ResultStore(tmp_path / "r.jsonl")
    polls = {"n": 0}

    def poll(seconds: float) -> None:
        polls["n"] += 1
        if polls["n"] == 3:
            raise KeyboardInterrupt
        time.sleep(0.002)

    gate = threading.Event()

    def run_fn(spec: RunSpec, c: RunConfig, attempt: int = 1) -> RunResult:
        gate.wait(0.05)
        return result(spec, attempt)

    summary = go(make_schedule(questions(30), ARMS, 1), cfg, store, clock, run_fn, poll=poll)
    assert summary.stopped_reason == "interrupted"
    assert all(r.question_id for r in store.load())  # file still readable
    assert len(store.load()) < 120


def test_parallel_workers_writing_progress_never_crash_or_lose_runs(
    cfg: RunConfig, clock: FakeTime, tmp_path: Path
) -> None:
    crashes: list[BaseException] = []
    old_hook = threading.excepthook
    threading.excepthook = lambda args: crashes.append(args.exc_value)  # type: ignore[arg-type]
    try:
        store = ResultStore(tmp_path / "r.jsonl")

        def run_fn(spec: RunSpec, c: RunConfig, attempt: int = 1) -> RunResult:
            return result(spec, attempt)

        summary = go(make_schedule(questions(30), ARMS, 4), cfg, store, clock, run_fn, workers=6,
                     progress_path=tmp_path / "out" / "progress.json")
    finally:
        threading.excepthook = old_hook
    assert crashes == []
    assert summary.done == 120 and len(store.completed()) == 120
    assert json.loads((tmp_path / "out" / "progress.json").read_text())["total"] == 120


def test_a_pause_that_would_outlast_the_wall_clock_stops_the_run_instead(
    cfg: RunConfig, clock: FakeTime, tmp_path: Path
) -> None:
    """A reset days away must not make the run 'sleep' past its 5-hour budget."""
    store = ResultStore(tmp_path / "r.jsonl")
    week = EPOCH + 7 * 86_400

    def run_fn(spec: RunSpec, c: RunConfig, attempt: int = 1) -> RunResult:
        return result(spec, attempt, error="usage limit reached", limit_reset=week,
                      error_kind="limit", letter=None, valid=False, correct=False)

    summary = go(make_schedule(questions(3), ARMS, 1), cfg, store, clock, run_fn,
                 wall_clock_s=3600.0)
    assert summary.stopped_reason == "wall_clock"
    assert clock.clock() < 3600.0 + 1000.0  # it did not sleep for a week


def test_a_crashing_run_fn_is_recorded_and_does_not_kill_the_worker(
    cfg: RunConfig, clock: FakeTime, tmp_path: Path
) -> None:
    store = ResultStore(tmp_path / "r.jsonl")
    state = {"raised": False}

    def run_fn(spec: RunSpec, c: RunConfig, attempt: int = 1) -> RunResult:
        if not state["raised"]:
            state["raised"] = True
            raise OSError("disk full")
        return result(spec, attempt)

    summary = go(make_schedule(questions(3), ARMS, 2), cfg, store, clock, run_fn)
    assert summary.done == 12 and summary.failed == 0
    assert any("disk full" in (r.error or "") for r in store.load())
    assert len(store.completed()) == 12


def test_ctrl_c_stops_new_arms_and_terminates_running_children(
    cfg: RunConfig, clock: FakeTime, tmp_path: Path
) -> None:
    store = ResultStore(tmp_path / "r.jsonl")
    calls = {"n": 0, "killed": 0}
    polls = {"n": 0}

    def poll(_s: float) -> None:
        polls["n"] += 1
        if polls["n"] == 2:
            raise KeyboardInterrupt
        time.sleep(0.01)

    def run_fn(spec: RunSpec, c: RunConfig, attempt: int = 1) -> RunResult:
        calls["n"] += 1
        time.sleep(0.05)
        return result(spec, attempt)

    def kill() -> int:
        calls["killed"] += 1
        return 1

    summary = go(make_schedule(questions(20), ARMS, 1), cfg, store, clock, run_fn, poll=poll,
                 workers=2, terminate_fn=kill)
    seen = calls["n"]
    time.sleep(0.4)
    assert summary.stopped_reason == "interrupted" and calls["killed"] == 1
    assert calls["n"] == seen  # nothing new started after the interrupt
    assert calls["n"] < 80


def test_method_failures_are_scored_wrong_after_retries_not_dropped(
    cfg: RunConfig, clock: FakeTime, tmp_path: Path
) -> None:
    """A timeout is the method failing to answer: it counts as wrong, never as 'no data'."""
    store = ResultStore(tmp_path / "r.jsonl")
    tries: Counter[tuple[str, str]] = Counter()

    def run_fn(spec: RunSpec, c: RunConfig, attempt: int = 1) -> RunResult:
        key = (spec.question.question_id, spec.arm)
        tries[key] += 1
        if spec.arm == "video_lens":
            return result(spec, attempt, error="timed out after 900s", error_kind="timeout",
                          letter=None, valid=False, correct=False)
        return result(spec, attempt)

    summary = go(make_schedule(questions(2), ARMS, 1), cfg, store, clock, run_fn,
                 method_attempts=2)
    assert tries[("000-1", "video_lens")] == 2  # one retry, then scored wrong
    assert summary.method_failures == 2 and summary.failed == 0 and summary.done == 8
    final = [r for r in store.load() if r.arm == "video_lens"][-1]
    assert final.error is None and final.error_kind == "method_failure"
    assert (final.valid, final.correct) == (False, False)
    assert ("000-1", "video_lens") in store.completed()


def test_infrastructure_failures_are_not_scored_wrong(cfg: RunConfig, clock: FakeTime,
                                                      tmp_path: Path) -> None:
    store = ResultStore(tmp_path / "r.jsonl")

    def run_fn(spec: RunSpec, c: RunConfig, attempt: int = 1) -> RunResult:
        if spec.arm == "uniform":
            return result(spec, attempt, error="claude exited with 1", error_kind="infra",
                          letter=None, valid=False, correct=False)
        return result(spec, attempt)

    summary = go(make_schedule(questions(1), ARMS, 1), cfg, store, clock, run_fn)
    assert summary.failed == 1 and summary.method_failures == 0
    assert ("000-1", "uniform") not in store.completed()


def test_summary_records_elapsed_time(cfg: RunConfig, clock: FakeTime, tmp_path: Path) -> None:
    def run_fn(spec: RunSpec, c: RunConfig, attempt: int = 1) -> RunResult:
        clock.advance(10.0)
        return result(spec, attempt)

    summary = go(make_schedule(questions(2), ARMS, 1), cfg, ResultStore(tmp_path / "r.jsonl"),
                 clock, run_fn)
    assert summary.elapsed_s >= 80.0
