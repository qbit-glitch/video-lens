"""Subtitle files to timed segments, plus cleanup of YouTube-style rolling captions.

Subtitle text is untrusted (the video's author wrote it). Parsing never executes or
interprets it; markup is stripped and the text is returned as plain strings.
"""
from __future__ import annotations

import html
import json
import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from video_lens.config import Settings
from video_lens.errors import ExtractionFailed
from video_lens.models import Segment
from video_lens.proc import find_tool, run_cmd

__all__ = ["clip", "collapse_rolling", "extract_embedded", "parse_subtitles", "pick_subtitle",
           "rank_subtitles"]

logger = logging.getLogger(__name__)

_TIME = re.compile(r"(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{1,3})")
_ARROW = re.compile(r"(\S+)\s*-->\s*(\S+)")
_TAG = re.compile(r"<[^>]*>")
_ASS = re.compile(r"\{[^}]*\}")
_TTML_P = re.compile(r"<p\b([^>]*)>(.*?)</p>", re.DOTALL)
_ATTR = r'\b{}="([^"]+)"'
_CONTIGUOUS = 0.5  # a repeated line only counts as a rolling repeat if cues touch
_MARKERS = re.compile(r"\[[^\]]*\]|\([^)]*\)|[♪♫♬🎵🎶]")


def _seconds(token: str) -> float | None:
    match = _TIME.search(token)
    if not match:
        return None
    hours, minutes, secs, millis = match.groups()
    return (int(hours or 0) * 3600 + int(minutes) * 60 + int(secs)
            + int(millis.ljust(3, "0")) / 1000)


def _clean(raw: str) -> str:
    """Strip markup, decode entities, drop empty lines; keep line breaks as ``\\n``."""
    lines: list[str] = []
    for line in raw.splitlines():
        text = html.unescape(_TAG.sub("", _ASS.sub("", line))).replace("\xa0", " ")
        text = re.sub(r"[ \t]+", " ", text).strip()
        if text and re.search(r"\w", _MARKERS.sub("", text)):  # drop "[Music]", "♪♪", "(applause)"
            lines.append(text)
    return "\n".join(lines)


def _parse_cues(text: str) -> list[Segment]:
    segments: list[Segment] = []
    for block in re.split(r"\n\s*\n", text.replace("\r\n", "\n").replace("\r", "\n")):
        lines = block.split("\n")
        arrow = next((i for i, line in enumerate(lines) if "-->" in line), None)
        if arrow is None:
            continue
        match = _ARROW.search(lines[arrow])
        if not match:
            continue
        start, end = _seconds(match.group(1)), _seconds(match.group(2))
        body = _clean("\n".join(lines[arrow + 1 :]))
        if start is None or end is None or not body:
            continue
        segments.append(Segment(start, max(start, end), body))
    return segments


def _parse_json3(text: str) -> list[Segment]:
    try:
        data: Any = json.loads(text)
    except json.JSONDecodeError:
        return []
    events = data.get("events") if isinstance(data, dict) else None
    segments: list[Segment] = []
    for event in events or []:
        if not isinstance(event, dict) or not event.get("segs"):
            continue
        body = _clean("".join(str(s.get("utf8", "")) for s in event["segs"] if isinstance(s, dict)))
        if not body:
            continue
        start = float(event.get("tStartMs", 0)) / 1000
        segments.append(Segment(start, start + float(event.get("dDurationMs", 0)) / 1000, body))
    return segments


def _parse_ttml(text: str) -> list[Segment]:
    segments: list[Segment] = []
    for attrs, inner in _TTML_P.findall(text):
        begin = re.search(_ATTR.format("begin"), attrs)
        end = re.search(_ATTR.format("end"), attrs)
        if not begin or not end:
            continue
        start, stop = _seconds(begin.group(1)), _seconds(end.group(1))
        body = _clean(re.sub(r"<br\s*/?>", "\n", inner))
        if start is not None and stop is not None and body:
            segments.append(Segment(start, max(start, stop), body))
    return segments


def parse_subtitles(path: Path) -> list[Segment]:
    """Parse srt, vtt, YouTube json3, or ttml into segments; unreadable input gives ``[]``."""
    try:
        text = path.read_bytes().decode("utf-8", errors="replace").lstrip("﻿")
    except OSError:
        return []
    suffix = path.suffix.lower()
    head = text.lstrip()[:200]
    if suffix in {".json3", ".json"} or head.startswith("{"):
        segments = _parse_json3(text)
    elif suffix in {".ttml", ".xml", ".srv3"} or head.startswith(("<?xml", "<tt")):
        segments = _parse_ttml(text)
    else:
        segments = _parse_cues(text)
    return sorted(segments, key=lambda s: (s.start, s.end))


def collapse_rolling(segments: Sequence[Segment]) -> list[Segment]:
    """Remove YouTube auto-caption repetition so each phrase appears once.

    Auto-captions repeat the previous cue's line inside the next cue and add tiny
    near-zero-length duplicate cues. A line is dropped only when it appeared in the
    immediately preceding cue and the cues touch, so genuine repeats ("yeah", pause,
    "yeah") survive.
    """
    out: list[Segment] = []
    previous: list[str] = []
    previous_end = float("-inf")
    for seg in segments:
        lines = [line for line in seg.text.split("\n") if line.strip()]
        contiguous = seg.start - previous_end <= _CONTIGUOUS
        fresh = [ln for ln in lines if not (contiguous and ln in previous)]
        if not fresh:
            if out:
                out[-1] = replace(out[-1], end=max(out[-1].end, seg.end))
        else:
            out.append(Segment(seg.start, seg.end, " ".join(fresh), seg.speaker))
        previous, previous_end = lines, max(previous_end, seg.end)
    return out


def clip(segments: Sequence[Segment], start: float, end: float) -> list[Segment]:
    """Segments that overlap ``(start, end)``; cues that only touch an edge are excluded."""
    return [s for s in segments if s.end > start and s.start < end]


def extract_embedded(video: Path, lang_index: int, out: Path, settings: Settings) -> Path | None:
    """Pull the ``lang_index``-th embedded subtitle stream to ``out`` (``None`` if impossible).

    Bitmap subtitle formats cannot be converted to text and also return ``None``.
    """
    cmd = [find_tool("ffmpeg"), "-hide_banner", "-loglevel", "error", "-y", "-i", str(video),
           "-map", f"0:s:{lang_index}", "-an", "-vn", str(out)]
    try:
        run_cmd(cmd, timeout=settings.tool_timeout_s)
    except ExtractionFailed as exc:
        logger.info("no extractable embedded subtitle %d: %s", lang_index, exc)
        return None
    return out if out.exists() and out.stat().st_size > 0 else None


def _family(code: str) -> str:
    return code.lower().removesuffix("-orig").split("-")[0].split("_")[0]


def rank_subtitles(files: Mapping[str, Path], langs: Sequence[str]) -> list[tuple[str, Path]]:
    """Every subtitle file, best first. Keys are ``"<manual|auto>:<lang>"``.

    Preferred languages come first, in the order given, manual before auto within each
    language, exact language codes before same-family variants. Whatever is left follows:
    manual tracks, then auto tracks. Callers try candidates in order, so one empty or
    corrupt file does not lose the others.
    """
    def kind_of(key: str) -> str:
        return key.partition(":")[0]

    def lang_of(key: str) -> str:
        return key.partition(":")[2]

    ranked: list[str] = []

    def add(keys: Sequence[str]) -> None:
        ranked.extend(k for k in keys if k not in ranked)

    for want in langs:
        for kind in ("manual", "auto"):
            keys = sorted(k for k in files if kind_of(k) == kind)
            add([k for k in keys if lang_of(k).lower() == want.lower()])
            add([k for k in keys if _family(lang_of(k)) == _family(want)])
    for kind in ("manual", "auto"):
        add(sorted(k for k in files if kind_of(k) == kind))
    return [(key, files[key]) for key in ranked]


def pick_subtitle(files: Mapping[str, Path], langs: Sequence[str]) -> tuple[str, Path] | None:
    """The single best subtitle file (see :func:`rank_subtitles`), or ``None`` if there are none."""
    ranked = rank_subtitles(files, langs)
    return ranked[0] if ranked else None
