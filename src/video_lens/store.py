"""Content-addressed on-disk cache with locking, atomic writes, and LRU eviction.

Layout: ``<root>/<video_id>/{record.json, frames/, source.*, transcript/, .last_used}``.
A video id is 12 hex characters derived from the source, so the same video is never
processed twice and ids from tool arguments can never escape the cache directory.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import os
import re
import shutil
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from video_lens.errors import InvalidArgument, NotFound
from video_lens.models import SCHEMA_VERSION, VideoRecord
from video_lens.security import Source

__all__ = ["Store", "canonical_url", "video_id_for"]

logger = logging.getLogger(__name__)

_ID_RE = re.compile(r"^[0-9a-f]{12}$")
_LOCK_NAME_RE = re.compile(r"^[a-z]{1,16}$")
_TRACKING = {"fbclid", "gclid", "igshid", "si", "feature", "pp", "ab_channel", "mc_cid",
             "mc_eid", "ref", "ref_src", "spm"}
_EDGE_BYTES = 1024 * 1024


def canonical_url(url: str) -> str:
    """Normalize a URL so tracking noise and fragments do not change its identity."""
    parsed = urlparse(url.strip())
    query = sorted(
        (k, v) for k, v in parse_qsl(parsed.query, keep_blank_values=True)
        if not k.lower().startswith("utm_") and k.lower() not in _TRACKING
    )
    return urlunparse((parsed.scheme.lower(), parsed.netloc.lower(), parsed.path or "/",
                       parsed.params, urlencode(query), ""))


def video_id_for(source: Source) -> str:
    """Stable 12-hex id: URL identity, or file path + size + mtime + head/tail bytes."""
    digest = hashlib.sha256()
    if source.kind == "url":
        digest.update(canonical_url(source.value).encode())
    else:
        path = Path(source.value).resolve()
        stat = path.stat()
        digest.update(f"{path}|{stat.st_size}|{stat.st_mtime_ns}".encode())
        with path.open("rb") as fh:
            digest.update(fh.read(_EDGE_BYTES))
            if stat.st_size > _EDGE_BYTES:
                fh.seek(max(_EDGE_BYTES, stat.st_size - _EDGE_BYTES))
                digest.update(fh.read(_EDGE_BYTES))
    return digest.hexdigest()[:12]


def _dir_size(path: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += (Path(root) / name).stat().st_size
            except OSError:
                continue
    return total


class Store:
    """The cache: one directory per video id under ``root``."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def _check(self, video_id: str) -> str:
        if not isinstance(video_id, str) or not _ID_RE.match(video_id):
            raise NotFound(
                f"unknown video id: {video_id!r}", hint="Use an id returned by video_ingest."
            )
        return video_id

    def video_dir(self, video_id: str) -> Path:
        """Directory for ``video_id`` (created on demand)."""
        path = self.root / self._check(video_id)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def path_for(self, video_id: str) -> Path:
        """Directory path for ``video_id`` without creating it (it may have been evicted)."""
        return self.root / self._check(video_id)

    @contextmanager
    def lock(self, video_id: str, name: str = "") -> Iterator[None]:
        """Exclusive cross-thread, cross-process lock for one video id.

        ``name`` selects an independent lock (``"index"`` for index builds), so a long index
        build never blocks an ingest of the same video or the reads that follow it.
        """
        if name and not _LOCK_NAME_RE.match(name):
            raise InvalidArgument(f"bad lock name: {name!r}", hint="Use 1-16 lowercase letters.")
        suffix = f".{name}" if name else ""
        lock_path = self.root / f"{self._check(video_id)}{suffix}.lock"
        with lock_path.open("a+") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)

    def save_record(self, rec: VideoRecord) -> None:
        """Write ``record.json`` atomically (temp file, fsync, rename)."""
        directory = self.video_dir(rec.video_id)
        final = directory / "record.json"
        tmp = directory / f"record.json.tmp-{os.getpid()}-{threading.get_ident()}"
        try:
            with tmp.open("w", encoding="utf-8") as fh:
                json.dump(rec.to_dict(), fh)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, final)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        self.touch(rec.video_id)

    def save_window(self, video_id: str, window: tuple[float, float]) -> None:
        """Remember which part of the source an ingest covered (``window.json``, atomic)."""
        directory = self.video_dir(video_id)
        tmp = directory / f"window.json.tmp-{os.getpid()}-{threading.get_ident()}"
        tmp.write_text(json.dumps({"start": window[0], "end": window[1]}), encoding="utf-8")
        os.replace(tmp, directory / "window.json")

    def load_window(self, video_id: str) -> tuple[float, float] | None:
        """The ingested ``(start, end)`` in source seconds, or ``None`` if never recorded."""
        path = self.root / self._check(video_id) / "window.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return (float(data["start"]), float(data["end"]))
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def _quarantine(self, video_id: str) -> None:
        src = self.root / video_id
        dst = self.root / f"{video_id}.stale-{time.time_ns()}"
        try:
            src.rename(dst)
            logger.warning("moved unreadable cache entry %s aside", video_id)
        except OSError:
            logger.exception("could not quarantine cache entry %s", video_id)

    def load_record(self, video_id: str, touch: bool = True) -> VideoRecord:
        """Read a record; corrupt or old-schema entries are moved aside and read as missing."""
        path = self.root / self._check(video_id) / "record.json"
        if not path.is_file():
            raise NotFound(f"unknown video id: {video_id}", hint="Call video_ingest first.")
        try:
            rec = VideoRecord.from_dict(json.loads(path.read_text(encoding="utf-8")))
            if rec.schema != SCHEMA_VERSION:
                raise ValueError(f"schema {rec.schema} != {SCHEMA_VERSION}")
        except (ValueError, KeyError, TypeError, OSError):
            self._quarantine(video_id)
            raise NotFound(
                f"cached data for {video_id} was unreadable and has been discarded",
                hint="Run video_ingest again.",
            ) from None
        if touch:
            self.touch(video_id)
        return rec

    def touch(self, video_id: str) -> None:
        """Mark the entry as recently used (drives LRU eviction)."""
        marker = self.root / self._check(video_id) / ".last_used"
        if marker.parent.is_dir():
            marker.touch()
            os.utime(marker, None)

    def list_records(self) -> list[VideoRecord]:
        """All readable records, newest first."""
        records: list[VideoRecord] = []
        for child in sorted(self.root.iterdir()):
            if child.is_dir() and _ID_RE.match(child.name):
                try:
                    records.append(self.load_record(child.name, touch=False))
                except NotFound:
                    continue
        return sorted(records, key=lambda r: r.created_at, reverse=True)

    def delete(self, video_id: str) -> bool:
        """Remove one entry; ``False`` if it did not exist."""
        directory = self.root / self._check(video_id)
        existed = directory.exists()
        shutil.rmtree(directory, ignore_errors=True)
        for lock in (self.root / f"{video_id}.lock", *self.root.glob(f"{video_id}.*.lock")):
            lock.unlink(missing_ok=True)
        return existed

    def _last_used(self, directory: Path) -> float:
        for name in (".last_used", "record.json"):
            try:
                return (directory / name).stat().st_mtime
            except OSError:
                continue
        return directory.stat().st_mtime

    def evict(self, max_bytes: int, keep: frozenset[str] = frozenset()) -> list[str]:
        """Drop stale entries, then least-recently-used ones, until under ``max_bytes``."""
        for stale in self.root.glob("*.stale-*"):
            shutil.rmtree(stale, ignore_errors=True)
        entries = [
            (self._last_used(c), c.name, _dir_size(c))
            for c in self.root.iterdir() if c.is_dir() and _ID_RE.match(c.name)
        ]
        total = sum(size for _t, _n, size in entries)
        removed: list[str] = []
        for _used, name, size in sorted(entries):
            if total <= max_bytes:
                break
            if name in keep:
                continue
            self.delete(name)
            total -= size
            removed.append(name)
        return removed
