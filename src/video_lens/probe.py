"""ffprobe-based media inspection."""
from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

from video_lens.config import Settings
from video_lens.errors import ExtractionFailed, ToolTimeout
from video_lens.models import VideoInfo
from video_lens.proc import find_tool, run_cmd
from video_lens.security import safe_lang

__all__ = ["display_size", "parse_probe", "probe_file"]

logger = logging.getLogger(__name__)

_UNREADABLE_HINT = "The file may be corrupt, truncated (an unfinished download), or not a video."
_VFR_TOLERANCE = 0.02
_OFFSET_EPS = 0.5  # start_time above this makes format.duration unreliable
_TAIL_SEEK = 30.0  # when scanning for the last packet, start this far before the end


def _rate(text: object) -> float | None:
    """Parse an ffprobe rational like ``30000/1001``; ``None`` for 0/0 or garbage."""
    if not isinstance(text, str) or "/" not in text:
        return None
    num, _, den = text.partition("/")
    try:
        n, d = float(num), float(den)
    except ValueError:
        return None
    return n / d if d > 0 and n > 0 else None


def _sar(text: object) -> float:
    if not isinstance(text, str) or ":" not in text:
        return 1.0
    a, _, b = text.partition(":")
    try:
        x, y = float(a), float(b)
    except ValueError:
        return 1.0
    return x / y if x > 0 and y > 0 else 1.0


def _positive(value: object) -> float | None:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def _rotation(stream: dict[str, Any]) -> int:
    raw: object = None
    for side in stream.get("side_data_list", []) or []:
        if "rotation" in side:
            raw = side["rotation"]
            break
    if raw is None:
        raw = (stream.get("tags") or {}).get("rotate")
    try:
        degrees = int(round(float(raw)))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0
    degrees %= 360
    return degrees if degrees in (0, 90, 180, 270) else 0


def _lower_tags(data: dict[str, Any]) -> dict[str, str]:
    tags = (data.get("format") or {}).get("tags") or {}
    return {str(k).lower(): str(v) for k, v in tags.items()}


def _is_real_video(stream: dict[str, Any]) -> bool:
    attached = (stream.get("disposition") or {}).get("attached_pic", 0)
    return stream.get("codec_type") == "video" and not attached


def parse_probe(
    data: dict[str, Any], path: str, packet_end: Callable[[float], float | None]
) -> VideoInfo:
    """Turn ffprobe JSON into :class:`VideoInfo`, or raise :class:`ExtractionFailed`.

    ``packet_end(seek_from)`` returns the end time of the last packet at or after
    ``seek_from`` seconds. It is only called when ``format.duration`` is missing, or when
    ``start_time`` is nonzero (some containers report the end timestamp as the duration).
    """
    streams: list[dict[str, Any]] = data.get("streams") or []
    videos = [s for s in streams if _is_real_video(s)]
    audios = [s for s in streams if s.get("codec_type") == "audio"]
    subs = [s for s in streams if s.get("codec_type") == "subtitle"]
    if not videos and not audios:
        raise ExtractionFailed("the file has no audio or video stream", hint=_UNREADABLE_HINT)

    fmt = data.get("format") or {}
    start = _positive(fmt.get("start_time")) or 0.0
    duration = _positive(fmt.get("duration"))
    if duration is None:
        durations = [d for s in streams if (d := _positive(s.get("duration"))) is not None]
        duration = max(durations) if durations else None
    if duration is None or start > _OFFSET_EPS:
        end = packet_end(max(0.0, (duration or 0.0) + start - _TAIL_SEEK))
        if end is not None and end > start:
            duration = end - start
    if duration is None or duration <= 0:
        raise ExtractionFailed("could not determine the media duration", hint=_UNREADABLE_HINT)

    video = videos[0] if videos else None
    audio = audios[0] if audios else None
    avg = _rate(video.get("avg_frame_rate")) if video else None
    real = _rate(video.get("r_frame_rate")) if video else None
    fps = avg or real or 0.0
    is_vfr = bool(avg and real and abs(avg - real) / real > _VFR_TOLERANCE)
    tags = _lower_tags(data)
    return VideoInfo(
        path=path,
        duration=float(duration),
        width=int(video.get("width") or 0) if video else 0,
        height=int(video.get("height") or 0) if video else 0,
        fps=float(fps),
        rotation=_rotation(video) if video else 0,
        has_video=video is not None,
        has_audio=audio is not None,
        is_vfr=is_vfr,
        is_audio_only=video is None,
        video_codec=video.get("codec_name") if video else None,
        audio_codec=audio.get("codec_name") if audio else None,
        title=tags.get("title"),
        uploader=tags.get("artist") or tags.get("author"),
        embedded_subtitle_langs=tuple(
            safe_lang((s.get("tags") or {}).get("language") or "und") for s in subs
        ),
        sar=_sar(video.get("sample_aspect_ratio")) if video else 1.0,
        audio_tracks=len(audios),
    )


def display_size(info: VideoInfo) -> tuple[int, int]:
    """Width and height as a viewer sees them: sample aspect ratio applied, rotation applied."""
    width = max(1, round(info.width * info.sar)) if info.width else 0
    height = info.height
    if info.rotation in (90, 270):
        width, height = height, width
    return (width, height)


def _packet_end(ffprobe: str, path: Path, settings: Settings, seek_from: float) -> float | None:
    """End time of the latest packet at or after ``seek_from`` (bounded by the tool timeout)."""
    try:
        res = run_cmd(
            [ffprobe, "-v", "error", "-read_intervals", f"{seek_from:.3f}%",
             "-show_entries", "packet=pts_time,duration_time", "-of", "csv=p=0",
             "-i", str(path)],
            timeout=settings.tool_timeout_s, check=False,
        )
    except ToolTimeout:
        logger.warning("packet scan timed out for %s", path)
        return None
    best = 0.0
    for line in res.stdout.splitlines():
        parts = line.split(",")
        pts = _positive(parts[0]) if parts else None
        dur = _positive(parts[1]) if len(parts) > 1 else 0.0
        if pts is not None:
            best = max(best, pts + (dur or 0.0))
    return best or None


def probe_file(path: Path, settings: Settings) -> VideoInfo:
    """Inspect a local media file; raises :class:`ExtractionFailed` if it is unreadable."""
    ffprobe = find_tool("ffprobe")
    res = run_cmd(
        [ffprobe, "-v", "error", "-print_format", "json", "-show_format", "-show_streams",
         "-i", str(path)],
        timeout=settings.tool_timeout_s, check=False,
    )
    if res.returncode != 0 or not res.stdout.strip():
        detail = res.stderr.strip().splitlines()[-1] if res.stderr.strip() else "ffprobe failed"
        raise ExtractionFailed(f"cannot read {path.name}: {detail}", hint=_UNREADABLE_HINT)
    try:
        data = json.loads(res.stdout)
    except json.JSONDecodeError as exc:
        raise ExtractionFailed(f"cannot parse ffprobe output for {path.name}",
                               hint=_UNREADABLE_HINT) from exc
    return parse_probe(data, str(path), lambda seek: _packet_end(ffprobe, path, settings, seek))
