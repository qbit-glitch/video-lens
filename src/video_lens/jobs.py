"""Background jobs: run long work off the request path, poll it, cancel it.

MCP clients time out on slow tool calls, so ingest runs as a job. A job is cancelled
cooperatively: the running function calls ``progress.stage(...)`` as it goes, and that
call raises :class:`JobCancelled` once cancellation was requested.
"""
from __future__ import annotations

import logging
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field

from video_lens.errors import NotFound, VideoLensError, error_payload

__all__ = ["Job", "JobCancelled", "JobManager", "ProgressReporter"]

logger = logging.getLogger(__name__)

_ACTIVE = {"queued", "running"}
_KEEP_FINISHED = 200


class JobCancelled(Exception):
    """Raised inside a job when cancellation was requested."""


@dataclass(frozen=True)
class Job:
    """A point-in-time snapshot of a job. ``state``: queued|running|done|failed|cancelled."""

    id: str
    key: str
    state: str
    stage: str
    progress: float
    result: object | None
    error: dict[str, str] | None
    started: float
    finished: float | None


@dataclass
class _Entry:
    id: str
    key: str
    started: float
    state: str = "queued"
    stage: str = "queued"
    progress: float = 0.0
    result: object | None = None
    error: dict[str, str] | None = None
    finished: float | None = None
    cancel: threading.Event = field(default_factory=threading.Event)
    done: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)
    future: Future[None] | None = None


def _snapshot(entry: _Entry) -> Job:
    with entry.lock:
        return Job(entry.id, entry.key, entry.state, entry.stage, entry.progress, entry.result,
                   entry.error, entry.started, entry.finished)


class ProgressReporter:
    """Reports stage and progress (0..1); inside a job it also carries cancellation."""

    def __init__(self, entry: _Entry | None = None) -> None:
        self._entry = entry
        self.history: list[tuple[str, float]] = []

    def stage(self, name: str, fraction: float = 0.0) -> None:
        """Record where the work is. Raises :class:`JobCancelled` if cancellation was requested."""
        fraction = min(1.0, max(0.0, fraction))
        if self._entry is None:
            self.history.append((name, fraction))
            return
        with self._entry.lock:
            self._entry.stage, self._entry.progress = name, fraction
        if self._entry.cancel.is_set():
            raise JobCancelled

    def cancelled(self) -> bool:
        """True once cancellation was requested."""
        return self._entry is not None and self._entry.cancel.is_set()


class JobManager:
    """Runs jobs on a small thread pool, de-duplicating by ``key`` while a job is active."""

    def __init__(self, workers: int) -> None:
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="video-lens-job")
        self._entries: dict[str, _Entry] = {}
        self._by_key: dict[str, str] = {}
        self._lock = threading.Lock()

    def submit(self, key: str, fn: Callable[[ProgressReporter], object]) -> Job:
        """Start ``fn`` as a job, or return the already-active job with the same ``key``."""
        with self._lock:
            existing = self._entries.get(self._by_key.get(key, ""))
            if existing is not None and existing.state in _ACTIVE:
                return _snapshot(existing)
            entry = _Entry(id=uuid.uuid4().hex[:12], key=key, started=time.time())
            self._entries[entry.id] = entry
            self._by_key[key] = entry.id
            self._trim()
            entry.future = self._pool.submit(self._run, entry, fn)
        return _snapshot(entry)

    def _trim(self) -> None:
        finished = [e for e in self._entries.values() if e.state not in _ACTIVE]
        excess = max(0, len(finished) - _KEEP_FINISHED)
        for old in sorted(finished, key=lambda e: e.started)[:excess]:
            del self._entries[old.id]
            if self._by_key.get(old.key) == old.id:
                del self._by_key[old.key]

    def _finish(self, entry: _Entry, state: str, result: object | None = None,
                error: dict[str, str] | None = None) -> None:
        with entry.lock:
            entry.state, entry.result, entry.error = state, result, error
            entry.finished = time.time()
            if state == "done":
                entry.progress = 1.0
        entry.done.set()

    def _run(self, entry: _Entry, fn: Callable[[ProgressReporter], object]) -> None:
        with entry.lock:
            if entry.cancel.is_set():
                pass
            else:
                entry.state = "running"
        if entry.cancel.is_set():
            self._finish(entry, "cancelled")
            return
        try:
            result = fn(ProgressReporter(entry))
        except JobCancelled:
            self._finish(entry, "cancelled")
        except VideoLensError as exc:
            self._finish(entry, "failed", error=error_payload(exc))
        except Exception:
            logger.exception("job %s failed unexpectedly", entry.id)
            self._finish(entry, "failed", error={
                "code": "internal", "message": "an unexpected error occurred",
                "hint": "Retry; if it keeps happening, check the video-lens server log.",
            })
        else:
            self._finish(entry, "done", result=result)

    def _entry(self, job_id: str) -> _Entry:
        with self._lock:
            entry = self._entries.get(job_id)
        if entry is None:
            raise NotFound(f"unknown job id: {job_id}", hint="Job ids come from video_ingest.")
        return entry

    def get(self, job_id: str) -> Job:
        """Snapshot of a job; raises :class:`NotFound` for an unknown id."""
        return _snapshot(self._entry(job_id))

    def wait(self, job_id: str, timeout: float) -> Job:
        """Block up to ``timeout`` seconds for the job to finish, then return its snapshot."""
        entry = self._entry(job_id)
        entry.done.wait(max(0.0, timeout))
        return _snapshot(entry)

    def cancel(self, job_id: str) -> bool:
        """Request cancellation. ``False`` if the job already finished."""
        entry = self._entry(job_id)
        with entry.lock:
            if entry.state not in _ACTIVE:
                return False
        entry.cancel.set()
        if entry.future is not None and entry.future.cancel():
            self._finish(entry, "cancelled")
        return True

    def shutdown(self) -> None:
        """Stop accepting work and cancel anything queued."""
        with self._lock:
            for entry in self._entries.values():
                entry.cancel.set()
        self._pool.shutdown(wait=False, cancel_futures=True)
