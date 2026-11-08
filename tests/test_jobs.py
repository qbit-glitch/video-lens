"""Tests for the background job manager."""
from __future__ import annotations

import threading
import time

import pytest

from video_lens.errors import DownloadFailed, NotFound
from video_lens.jobs import JobManager, ProgressReporter


@pytest.fixture
def manager() -> JobManager:
    jm = JobManager(workers=2)
    yield jm  # type: ignore[misc]
    jm.shutdown()


def test_same_key_submitted_twice_runs_once(manager: JobManager) -> None:
    gate = threading.Event()
    runs: list[int] = []

    def work(_p: ProgressReporter) -> str:
        runs.append(1)
        gate.wait(5)
        return "done"

    first = manager.submit("k", work)
    second = manager.submit("k", work)
    assert first.id == second.id
    gate.set()
    assert manager.wait(first.id, 5).state == "done"
    assert len(runs) == 1
    assert manager.get(first.id).result == "done"


def test_a_finished_key_can_be_submitted_again(manager: JobManager) -> None:
    first = manager.submit("k", lambda _p: 1)
    manager.wait(first.id, 5)
    second = manager.submit("k", lambda _p: 2)
    assert second.id != first.id
    assert manager.wait(second.id, 5).result == 2


def test_failed_job_carries_coded_error(manager: JobManager) -> None:
    def work(_p: ProgressReporter) -> None:
        raise DownloadFailed("Private video", hint="use cookies", code="private")

    job = manager.wait(manager.submit("k", work).id, 5)
    assert job.state == "failed"
    assert job.error == {"code": "private", "message": "Private video", "hint": "use cookies"}
    assert job.result is None
    assert job.finished is not None


def test_unexpected_exception_becomes_a_generic_internal_error(manager: JobManager) -> None:
    def work(_p: ProgressReporter) -> None:
        raise RuntimeError("secret detail at /Users/someone/private.py")

    job = manager.wait(manager.submit("k", work).id, 5)
    assert job.state == "failed"
    assert job.error is not None and job.error["code"] == "internal"
    assert "secret" not in job.error["message"] and "secret" not in job.error["hint"]


def test_cancel_stops_a_running_job(manager: JobManager) -> None:
    started = threading.Event()

    def work(progress: ProgressReporter) -> None:
        started.set()
        for _ in range(500):
            progress.stage("working", 0.1)  # raises once cancelled
            time.sleep(0.01)

    job = manager.submit("k", work)
    assert started.wait(5)
    assert manager.cancel(job.id) is True
    assert manager.wait(job.id, 5).state == "cancelled"
    assert manager.cancel(job.id) is False  # already finished


def test_wait_timeout_returns_running_job_without_blocking_forever(manager: JobManager) -> None:
    gate = threading.Event()
    job = manager.submit("k", lambda _p: gate.wait(5))
    began = time.monotonic()
    snapshot = manager.wait(job.id, 0.05)
    assert time.monotonic() - began < 2
    assert snapshot.state in {"queued", "running"}
    gate.set()
    assert manager.wait(job.id, 5).state == "done"


def test_progress_and_stage_are_visible_in_snapshots(manager: JobManager) -> None:
    seen = threading.Event()
    release = threading.Event()

    def work(progress: ProgressReporter) -> None:
        progress.stage("transcribing", 0.5)
        seen.set()
        release.wait(5)

    job = manager.submit("k", work)
    assert seen.wait(5)
    snap = manager.get(job.id)
    assert (snap.stage, snap.progress, snap.state) == ("transcribing", 0.5, "running")
    release.set()
    manager.wait(job.id, 5)


def test_get_unknown_job_raises_not_found(manager: JobManager) -> None:
    with pytest.raises(NotFound):
        manager.get("nope")


def test_standalone_reporter_records_history() -> None:
    reporter = ProgressReporter()
    reporter.stage("a", 0.1)
    reporter.stage("b", 2.0)
    assert reporter.history == [("a", 0.1), ("b", 1.0)]
    assert reporter.cancelled() is False
