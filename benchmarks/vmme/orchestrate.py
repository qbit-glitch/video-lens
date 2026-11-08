"""Run a schedule on the subscription: parallel, resumable, limit-aware.

A worker owns one whole question and runs its arms one after another, so stopping at any
moment leaves complete paired data for every earlier question. A subscription usage limit
pauses every worker until the reset time; the harness also pauses itself when the 5-hour
window is nearly used up, instead of running into the wall.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import groupby
from pathlib import Path

from benchmarks.vmme.data import Question
from benchmarks.vmme.prepare import Prepared
from benchmarks.vmme.runner import Arm, RunConfig, RunResult, RunSpec, run_one, terminate_children
from benchmarks.vmme.store import ResultStore

__all__ = ["RunSummary", "run_all"]

logger = logging.getLogger(__name__)

_SLICE_S = 30.0  # longest single sleep, so pauses stay responsive to a stop request
_MARGIN_S = 60.0  # added to a reset time: resume a little after the window reopens
_BACKOFF_S = 5.0


@dataclass(frozen=True)
class RunSummary:
    """What a call to :func:`run_all` did."""

    done: int
    skipped: int
    failed: int
    paused_seconds: float
    stopped_reason: str  # finished | wall_clock | interrupted
    elapsed_s: float = 0.0
    method_failures: int = 0  # pairs scored wrong after the method timed out or errored


class _State:
    """Shared mutable run state, guarded by one lock."""

    def __init__(self, total: int) -> None:
        self.lock = threading.Lock()
        self.total = total
        self.done = 0
        self.skipped = 0
        self.failed = 0
        self.method_failures = 0
        self.paused_seconds = 0.0
        self.pause_until = 0.0  # epoch seconds
        self.stop = threading.Event()
        self.reason = "finished"
        self.utilization: float | None = None

    def pause(self, until: float, now: float) -> None:
        with self.lock:
            if until > self.pause_until:
                self.paused_seconds += until - max(now, self.pause_until)
                self.pause_until = until


_WRITE_LOCK = threading.Lock()


def _atomic_write(path: Path, payload: dict[str, object]) -> None:
    """Write JSON atomically; concurrent callers are serialized and never share a temp file."""
    with _WRITE_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(payload, indent=1), encoding="utf-8")
        os.replace(tmp, path)


def run_all(  # noqa: PLR0913  (the clock and sleep hooks make this testable without waiting)
    schedule: Sequence[tuple[Question, Arm]], prepared: Mapping[str, Prepared], cfg: RunConfig,
    store: ResultStore, *, workers: int, wall_clock_s: float, max_attempts: int = 3,
    grace_s: float = 900.0, pause_at_utilization: float | None = 0.97,
    progress_path: Path | None = None, run_fn: Callable[..., RunResult] = run_one,
    sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic,
    now: Callable[[], float] = time.time, poll: Callable[[float], None] = time.sleep,
    method_attempts: int = 2, terminate_fn: Callable[[], int] = terminate_children,
) -> RunSummary:
    """Run every pending pair of ``schedule``; see the module docstring for the guarantees."""
    completed = store.completed()
    groups: list[list[tuple[Question, Arm]]] = []
    skipped = 0
    for _, items in groupby(schedule, key=lambda pair: pair[0].question_id):
        pending = []
        for pair in items:
            if (pair[0].question_id, pair[1]) in completed:
                skipped += 1
            else:
                pending.append(pair)
        if pending:
            groups.append(pending)
    state = _State(len(schedule))
    state.skipped = skipped
    started = clock()
    deadline = started + wall_clock_s
    queue = list(reversed(groups))
    queue_lock = threading.Lock()

    def write_progress() -> None:
        if progress_path is None:
            return
        with state.lock:
            payload: dict[str, object] = {
                "total": state.total, "done": state.done, "skipped": state.skipped,
                "failed": state.failed, "paused_seconds": state.paused_seconds,
                "elapsed_s": clock() - started, "pause_until": state.pause_until,
                "five_hour_utilization": state.utilization, "stopped_reason": state.reason,
                "updated_at": now()}
        _atomic_write(progress_path, payload)

    def wait_out_pause() -> bool:
        """Sleep until any pause ends; ``False`` if the run must stop instead."""
        while not state.stop.is_set():
            remaining = state.pause_until - now()
            if remaining <= 0:
                return True  # nothing to wait for: a started question is allowed to finish
            if clock() >= deadline:  # only a run that must WAIT is stopped by the wall clock
                state.reason = "wall_clock" if state.reason == "finished" else state.reason
                state.stop.set()
                return False
            sleep(min(remaining, _SLICE_S))
        return False

    def crashed(spec: RunSpec, attempt: int, exc: Exception) -> RunResult:
        logger.exception("run_fn crashed for %s/%s", spec.question.question_id, spec.arm)
        return RunResult(
            question_id=spec.question.question_id, arm=spec.arm, text="", letter=None,
            valid=False, correct=False, turns=0, seconds=0.0, input_tokens=0, output_tokens=0,
            cache_read_tokens=0, cache_write_tokens=0, cost_list_usd=None, isolation_problems=(),
            error=f"harness exception: {exc!r}"[:300], limit_reset=None, attempt=attempt,
            finished_at=now(), error_kind="infra")

    def run_pair(question: Question, arm: Arm) -> None:
        failures = 0
        while not state.stop.is_set():
            if clock() >= deadline + grace_s:
                state.reason = "wall_clock" if state.reason == "finished" else state.reason
                return
            if not wait_out_pause():
                return
            spec = RunSpec(question, arm, prepared.get(question.video_key))
            attempt = store.attempts(question.question_id, arm) + 1
            try:
                result = run_fn(spec, cfg, attempt=attempt)
            except Exception as exc:  # a crash must cost one attempt, never the worker
                result = crashed(spec, attempt, exc)
            store.append(result)
            with state.lock:
                if result.five_hour_utilization is not None:
                    state.utilization = result.five_hour_utilization
            if result.limit_reset:
                state.pause(result.limit_reset + _MARGIN_S, now())
                write_progress()
                continue  # a limit is not a failure: wait it out and try again
            resets_at = result.five_hour_resets_at
            if (pause_at_utilization is not None and resets_at is not None
                    and result.five_hour_utilization is not None
                    and result.five_hour_utilization >= pause_at_utilization):
                state.pause(resets_at + _MARGIN_S, now())
            if result.error is None and not result.isolation_problems:
                with state.lock:
                    state.done += 1
                write_progress()
                return
            failures += 1
            method = result.error_kind in ("timeout", "run_error") and not result.isolation_problems
            if method and failures >= method_attempts:
                # The method did not answer within budget: that is a wrong answer, not missing data.
                store.append(replace(result, error=None, error_kind="method_failure", valid=False,
                                     correct=False, letter=None, attempt=attempt + 1,
                                     text=result.text or f"[{result.error}]"))
                with state.lock:
                    state.done += 1
                    state.method_failures += 1
                write_progress()
                return
            if not method and failures >= max_attempts:
                logger.warning("giving up on %s/%s: %s", question.question_id, arm,
                               result.error or result.isolation_problems)
                with state.lock:
                    state.failed += 1
                write_progress()
                return
            sleep(_BACKOFF_S * failures)

    def worker() -> None:
        while True:
            if state.stop.is_set() or clock() >= deadline:
                if clock() >= deadline:
                    state.reason = "wall_clock" if state.reason == "finished" else state.reason
                return
            with queue_lock:
                if not queue:
                    return
                group = queue.pop()
            for question, arm in group:
                if state.stop.is_set() or clock() >= deadline + grace_s:
                    if not state.stop.is_set():
                        state.reason = "wall_clock"
                    return
                run_pair(question, arm)

    threads = [threading.Thread(target=worker, name=f"vmme-worker-{i}", daemon=True)
               for i in range(max(1, workers))]
    for thread in threads:
        thread.start()
    try:
        while any(t.is_alive() for t in threads):
            poll(0.05)
    except KeyboardInterrupt:
        state.stop.set()
        state.reason = "interrupted"
        terminate_fn()  # claude runs live in their own process groups and would outlive us
        for thread in threads:
            thread.join(timeout=5)
    if state.reason == "finished" and queue and clock() >= deadline:
        state.reason = "wall_clock"
    write_progress()
    return RunSummary(state.done, state.skipped, state.failed, state.paused_seconds, state.reason,
                      clock() - started, state.method_failures)
