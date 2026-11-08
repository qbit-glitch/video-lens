"""Real video durations and the choice of ~5-minute videos.

Video-MME labels videos by class (short / medium / long) only; the medium class spans
4 to 15 minutes, so real durations are probed (without downloading) before selecting.
"""
from __future__ import annotations

import json
import logging
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import yt_dlp

from benchmarks.vmme.data import VideoMeta

__all__ = ["Selection", "choose_range", "default_extractor", "fetch_durations", "select_videos"]

logger = logging.getLogger(__name__)

DEFAULT_RANGES: tuple[tuple[float, float], ...] = ((270.0, 330.0), (240.0, 360.0))


def default_extractor(url: str) -> float | None:
    """Duration in seconds from yt-dlp metadata (no download), or ``None``."""
    opts = {"quiet": True, "no_warnings": True, "skip_download": True, "noplaylist": True,
            "socket_timeout": 30}
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=False)
    duration = info.get("duration") if isinstance(info, dict) else None
    return float(duration) if isinstance(duration, (int, float)) else None


def _load(cache_file: Path) -> dict[str, dict[str, object]]:
    try:
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        return {"durations": dict(data.get("durations", {})),
                "failed": dict(data.get("failed", {}))}
    except (OSError, ValueError):
        return {"durations": {}, "failed": {}}


def fetch_durations(videos: Sequence[VideoMeta], cache_file: Path, *,
                    extractor: Callable[[str], float | None] | None = None,
                    workers: int = 8) -> dict[str, float]:
    """``video_key -> seconds`` for every video that could be probed.

    Results, including failures, are cached in ``cache_file`` so reruns make no new calls.
    """
    probe = extractor or default_extractor
    cache = _load(cache_file)
    durations: dict[str, float] = {
        k: float(v) for k, v in cache["durations"].items()  # type: ignore[arg-type]
    }
    failed: dict[str, object] = dict(cache["failed"])
    todo = [v for v in videos if v.video_key not in durations and v.video_key not in failed]

    def one(meta: VideoMeta) -> tuple[str, float | None, str | None]:
        try:
            return meta.video_key, probe(meta.url), None
        except Exception as exc:  # any extractor failure is a recorded exclusion, not a crash
            return meta.video_key, None, str(exc)[:200]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for key, seconds, error in pool.map(one, todo):
            if seconds is not None:
                durations[key] = seconds
            else:
                failed[key] = error or "no duration reported"
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_file.with_suffix(".tmp")
    payload = {"durations": durations, "failed": failed}
    tmp.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    tmp.replace(cache_file)
    return {v.video_key: durations[v.video_key] for v in videos if v.video_key in durations}


@dataclass(frozen=True)
class Selection:
    """Chosen videos and why each other video was left out."""

    selected: tuple[VideoMeta, ...]
    excluded: dict[str, str]


def select_videos(videos: Sequence[VideoMeta], durations: Mapping[str, float], lo: float,
                  hi: float, duration_class: str = "medium") -> Selection:
    """Videos of ``duration_class`` whose real duration is within ``[lo, hi]`` seconds."""
    chosen: list[VideoMeta] = []
    excluded: dict[str, str] = {}
    for meta in videos:
        if meta.duration_class != duration_class:
            excluded[meta.video_key] = "wrong class"
        elif meta.video_key not in durations:
            excluded[meta.video_key] = "duration unknown"
        elif not lo <= durations[meta.video_key] <= hi:
            excluded[meta.video_key] = "outside range"
        else:
            chosen.append(meta)
    return Selection(tuple(chosen), excluded)


def choose_range(videos: Sequence[VideoMeta], durations: Mapping[str, float],
                 ranges: Sequence[tuple[float, float]] = DEFAULT_RANGES, minimum: int = 30,
                 duration_class: str = "medium") -> tuple[float, float]:
    """The first range with at least ``minimum`` videos, else the widest range."""
    for lo, hi in ranges:
        if len(select_videos(videos, durations, lo, hi, duration_class).selected) >= minimum:
            return (lo, hi)
    return max(ranges, key=lambda r: r[1] - r[0])
