"""Append-only, crash-safe storage of run results (one JSON object per line)."""
from __future__ import annotations

import fcntl
import json
import logging
import os
import threading
from pathlib import Path

from benchmarks.vmme.runner import Arm, RunResult

__all__ = ["ResultStore"]

logger = logging.getLogger(__name__)


class ResultStore:
    """``results.jsonl``: every attempt is kept; ``completed()`` says which pairs are done."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()

    def append(self, result: RunResult) -> None:
        """Write one line, flushed and fsynced, under a thread lock and a file lock."""
        line = json.dumps(result.to_dict(), sort_keys=True) + "\n"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, self.path.open("ab+") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                fh.seek(0, os.SEEK_END)
                size = fh.tell()
                if size:
                    fh.seek(size - 1)
                    if fh.read(1) != b"\n":  # a torn final line from a crash: start a fresh line
                        fh.write(b"\n")
                fh.write(line.encode("utf-8"))
                fh.flush()
                os.fsync(fh.fileno())
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)

    def load(self) -> list[RunResult]:
        """All results in file order; unreadable lines (such as a torn last line) are skipped."""
        try:
            raw = self.path.read_text(encoding="utf-8", errors="replace")
        except FileNotFoundError:
            return []
        results: list[RunResult] = []
        for number, line in enumerate(raw.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                results.append(RunResult.from_dict(json.loads(line)))
            except (ValueError, TypeError, KeyError):
                logger.warning("%s line %d is unreadable and was skipped", self.path, number)
        return results

    def completed(self) -> set[tuple[str, Arm]]:
        """Pairs with a usable result: no isolation problem, no infrastructure error."""
        done: set[tuple[str, Arm]] = set()
        for r in self.load():
            if not r.isolation_problems and r.error is None and r.limit_reset is None:
                done.add((r.question_id, r.arm))  # type: ignore[arg-type]
        return done

    def attempts(self, question_id: str, arm: Arm) -> int:
        """How many times this pair has been tried, successful or not."""
        return sum(1 for r in self.load() if r.question_id == question_id and r.arm == arm)
