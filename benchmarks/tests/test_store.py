"""Tests for the append-only result store."""
from __future__ import annotations

import threading
from dataclasses import replace
from pathlib import Path

from benchmarks.vmme.runner import RunResult
from benchmarks.vmme.store import ResultStore


def result(qid: str = "001-1", arm: str = "blind", **kw: object) -> RunResult:
    base: dict[str, object] = dict(
        question_id=qid, arm=arm, text="C", letter="C", valid=True, correct=True, turns=1,
        seconds=1.0, input_tokens=1, output_tokens=1, cache_read_tokens=0, cache_write_tokens=0,
        cost_list_usd=0.01, isolation_problems=(), error=None, limit_reset=None, attempt=1,
        finished_at=1.0)
    base.update(kw)
    return RunResult(**base)  # type: ignore[arg-type]


def test_append_load_round_trip(tmp_path: Path) -> None:
    store = ResultStore(tmp_path / "r" / "results.jsonl")
    a, b = result("001-1", "blind"), result("001-1", "uniform", correct=False)
    store.append(a)
    store.append(b)
    assert store.load() == [a, b]
    assert ResultStore(tmp_path / "r" / "results.jsonl").load() == [a, b]


def test_load_of_a_missing_file_is_empty(tmp_path: Path) -> None:
    assert ResultStore(tmp_path / "none.jsonl").load() == []


def test_torn_last_line_is_ignored(tmp_path: Path) -> None:
    path = tmp_path / "results.jsonl"
    store = ResultStore(path)
    store.append(result("001-1"))
    with path.open("a") as fh:
        fh.write('{"question_id": "001-2", "arm": "bl')  # a crash mid-write
    assert [r.question_id for r in store.load()] == ["001-1"]
    store.append(result("001-3"))  # appending afterwards still produces a readable file
    assert [r.question_id for r in store.load()] == ["001-1", "001-3"]


def test_results_with_isolation_problems_do_not_count_as_completed_and_are_retried(
    tmp_path: Path,
) -> None:
    store = ResultStore(tmp_path / "r.jsonl")
    store.append(result("001-1", "blind"))
    store.append(result("001-1", "uniform", isolation_problems=("unexpected tools: Bash",)))
    store.append(result("001-1", "video_lens", error="timed out after 600s"))
    store.append(result("001-1", "uniform_speech", limit_reset=5.0, error="usage limit reached"))
    assert store.completed() == {("001-1", "blind")}


def test_an_invalid_answer_is_completed_not_retried(tmp_path: Path) -> None:
    store = ResultStore(tmp_path / "r.jsonl")
    store.append(result("001-1", "blind", letter=None, valid=False, correct=False))
    assert store.completed() == {("001-1", "blind")}


def test_attempts_counts_every_try(tmp_path: Path) -> None:
    store = ResultStore(tmp_path / "r.jsonl")
    for n in (1, 2, 3):
        store.append(result("001-1", "uniform", attempt=n, error="x"))
    store.append(result("001-1", "blind"))
    assert store.attempts("001-1", "uniform") == 3 and store.attempts("001-1", "blind") == 1
    assert store.attempts("009-9", "blind") == 0


def test_concurrent_appends_do_not_interleave(tmp_path: Path) -> None:
    store = ResultStore(tmp_path / "r.jsonl")
    big = "x" * 5000

    def writer(i: int) -> None:
        for j in range(20):
            store.append(replace(result(f"{i:03d}-{j}"), text=big))

    threads = [threading.Thread(target=writer, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    loaded = store.load()
    assert len(loaded) == 160 and len({r.question_id for r in loaded}) == 160
