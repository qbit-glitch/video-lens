"""Fetch benchmark videos: HTTP range reads from the official zips, then yt-dlp as a fallback.

Reading a zip's central directory and one member needs only a few range requests, so the
101 GB dataset never has to be downloaded whole.
"""
from __future__ import annotations

import logging
import shutil
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from remotezip import RemoteZip

from benchmarks.vmme.data import VideoMeta
from video_lens.config import Settings
from video_lens.errors import VideoLensError
from video_lens.fetch import FetchOptions, fetch
from video_lens.probe import probe_file
from video_lens.security import Source

__all__ = ["CHUNKS", "FetchedVideo", "ZipEntry", "build_zip_index", "fetch_all", "fetch_video",
           "remote_zip_opener"]

logger = logging.getLogger(__name__)

_BASE = "https://huggingface.co/datasets/lmms-eval/Video-MME/resolve/main"
CHUNKS: tuple[str, ...] = tuple(f"{_BASE}/videos_chunked_{n:02d}.zip" for n in range(1, 21))
_COPY = 1024 * 1024


# An opener returns a context manager with ``namelist()`` and ``open(name)`` (a ZipFile).
Opener = Callable[[str], Any]


def remote_zip_opener(url: str) -> Any:
    """Open a remote zip with HTTP range requests."""
    return RemoteZip(url)


@dataclass(frozen=True)
class ZipEntry:
    """Where a video lives: which zip and which member."""

    chunk: str
    name: str


@dataclass(frozen=True)
class FetchedVideo:
    """A fetched video, or why there isn't one."""

    path: Path | None
    source: str  # "zip" | "yt-dlp" | "none"
    error: str | None
    duration: float | None


def build_zip_index(chunks: Sequence[str],
                    opener: Opener = remote_zip_opener) -> dict[str, ZipEntry]:
    """``youtube id -> ZipEntry`` from each zip's central directory (nothing is downloaded)."""
    index: dict[str, ZipEntry] = {}
    for chunk in chunks:
        with opener(chunk) as archive:
            for name in archive.namelist():
                if name.endswith("/"):
                    continue
                index.setdefault(PurePosixPath(name).stem, ZipEntry(chunk, name))
    return index


def _ytdlp_fallback(meta: VideoMeta, dest: Path, settings: Settings) -> Path:
    result = fetch(Source("url", meta.url), dest, FetchOptions(max_height=720), settings)
    return result.video_path


def _extract(entry: ZipEntry, dest: Path, stem: str, opener: Opener) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    suffix = PurePosixPath(entry.name).suffix or ".mp4"
    final, part = dest / f"{stem}{suffix}", dest / f"{stem}{suffix}.part"
    try:
        with opener(entry.chunk) as archive, part.open("wb") as out:
            with archive.open(entry.name) as src:
                shutil.copyfileobj(src, out, _COPY)
        part.replace(final)
    finally:
        part.unlink(missing_ok=True)
    return final


def _validated(path: Path, source: str, settings: Settings) -> FetchedVideo:
    try:
        info = probe_file(path, settings)
    except VideoLensError as exc:
        path.unlink(missing_ok=True)
        message = f"downloaded file could not be decoded: {exc.message}"
        return FetchedVideo(None, "none", message, None)
    return FetchedVideo(path, source, None, info.duration)


def fetch_video(meta: VideoMeta, dest_dir: Path, index: Mapping[str, ZipEntry],
                settings: Settings, *, opener: Opener = remote_zip_opener,
                ytdlp_fallback: bool = True,
                fallback_fn: Callable[[VideoMeta, Path], Path] | None = None) -> FetchedVideo:
    """Fetch one video; never raises for an unavailable or undecodable video."""
    problems: list[str] = []
    entry = index.get(meta.youtube_id)
    if entry is not None:
        try:
            got = _validated(_extract(entry, dest_dir, meta.youtube_id, opener), "zip", settings)
        except Exception as exc:  # network and zip errors are recorded, then the fallback runs
            got = FetchedVideo(None, "none", f"zip extraction failed: {exc}", None)
        if got.path is not None:
            return got
        problems.append(got.error or "zip extraction failed")
    else:
        problems.append("not found in the official zips")
    if ytdlp_fallback or fallback_fn is not None:
        runner = fallback_fn or (lambda m, d: _ytdlp_fallback(m, d, settings))
        try:
            dest_dir.mkdir(parents=True, exist_ok=True)
            got = _validated(runner(meta, dest_dir), "yt-dlp", settings)
        except Exception as exc:  # unavailable/private/geo-blocked: recorded, not fatal
            problems.append(f"yt-dlp failed: {exc}")
        else:
            if got.path is not None:
                return got
            problems.append(got.error or "yt-dlp result unusable")
    return FetchedVideo(None, "none", "; ".join(problems), None)


def _existing(meta: VideoMeta, dest_dir: Path, settings: Settings) -> FetchedVideo | None:
    for path in sorted(dest_dir.glob(f"{meta.youtube_id}.*")):
        if path.suffix in {".part", ".json"}:
            continue
        try:
            info = probe_file(path, settings)
        except VideoLensError:
            continue
        return FetchedVideo(path, "cached", None, info.duration)
    return None


def fetch_all(videos: Sequence[VideoMeta], dest_dir: Path, index: Mapping[str, ZipEntry],
              settings: Settings, workers: int = 4, *, opener: Opener = remote_zip_opener,
              fallback_fn: Callable[[VideoMeta, Path], Path] | None = None,
              ytdlp_fallback: bool = True) -> dict[str, FetchedVideo]:
    """Fetch many videos in parallel; files that already decode are reused."""
    def one(meta: VideoMeta) -> tuple[str, FetchedVideo]:
        cached = _existing(meta, dest_dir, settings)
        if cached is not None:
            return meta.video_key, cached
        return meta.video_key, fetch_video(meta, dest_dir, index, settings, opener=opener,
                                           ytdlp_fallback=ytdlp_fallback, fallback_fn=fallback_fn)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(pool.map(one, videos))
