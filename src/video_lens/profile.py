"""Content profiles: measure a video cheaply, then pick how densely to sample it.

``measure_signals`` looks at a few short bursts of low-resolution frames (so cost does
not grow with video length) and the audio's silence. ``choose_profile`` turns those
signals into a named :class:`Profile`; the thresholds below were tuned on the synthetic
corpus (``tests/corpus.py``) and are the knobs to adjust against real footage.
"""
from __future__ import annotations

import logging
import math
import re
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import numpy.typing as npt
from PIL import Image

from video_lens.config import Settings
from video_lens.errors import ExtractionFailed, InvalidArgument
from video_lens.models import Profile, SamplingParams, VideoInfo
from video_lens.proc import find_tool, run_cmd

__all__ = ["PROFILES", "SILENT_RATIO", "Signals", "choose_profile", "measure_signals",
           "signals_from_frames"]

logger = logging.getLogger(__name__)

Gray = npt.NDArray[np.float32]

# --- measurement
_FPS = 4  # burst sampling rate
_BURST_SECONDS = 5.0
_BURSTS = 6
_SHORT_WINDOW = 30.0  # windows up to this long are measured whole
_WIDTH = 96
_CUT_DIFF = 0.12  # global mean change at or above this between samples is a hard cut
_STATIC_DIFF = 0.004  # below this (and nothing local) a pair counts as static
_LOCAL_CELL = 0.05  # a 16x9-grid cell changing more than this is local motion
_GRID = (9, 16)
_AUDIO_SPAN = 600.0  # analyse at most this much audio for silence
_SILENCE_FLOOR = "-45dB"

# --- decisions
_FAST_CUT_RATE = 0.5  # cuts per second
_BROADCAST_RATE = 0.1
_SLIDES_STATIC = 0.9
_LOCAL_NONE = 0.1
_LOCAL_MOTION_MIN = 0.3
_SCREEN_LOCAL_MIN = 0.2  # screens change in bursts, so they need less motion to qualify
_SCREEN_STATIC_MIN = 0.3  # screens idle; camera footage is never perfectly still (real: 0.00)
_TALKING_MAX_MOTION = 0.03  # a talking head moves a little (0.008); handheld footage a lot (0.057)
_EDGE_TEXT = 0.025  # calibrated on the synthetic corpus; re-tune on real footage
SILENT_RATIO = 0.95
_MAX_FPS = 2.0  # never plan more than this many frames per second of window
_MIN_LOOKS = 8  # a short clip still gets about this many time-floor looks
_MIN_FLOOR = 2.0  # but never denser than one look per this many seconds
_EFFORT = {"low": 0.4, "medium": 1.0, "high": 2.0}

# SamplingParams(scene_threshold, floor_interval s, max_frames, frame_width,
#                dedup_threshold, adaptive, text_anchors)
PROFILES: dict[str, SamplingParams] = {
    "slides": SamplingParams(0.08, 30.0, 120, 1280, 0.02, False, True),
    "screen": SamplingParams(0.05, 10.0, 150, 1600, 0.015, True, True),
    "talking_head": SamplingParams(0.25, 20.0, 80, 960, 0.06, False, False),
    "broadcast": SamplingParams(0.30, 8.0, 150, 1024, 0.06, False, False),
    "fast_cut": SamplingParams(0.35, 2.0, 200, 768, 0.08, False, False),
    "general": SamplingParams(0.30, 10.0, 120, 1024, 0.05, False, False),
    "silent": SamplingParams(0.25, 8.0, 150, 1024, 0.05, False, False),
    "music_only": SamplingParams(0.30, 8.0, 150, 1024, 0.05, False, False),
    "audio_only": SamplingParams(0.0, 0.0, 0, 0, 0.0, False, False),
}


@dataclass(frozen=True)
class Signals:
    """Cheap measurements of what a video looks and sounds like."""

    scene_rate: float  # hard cuts per second
    motion: float  # mean global change between samples (excluding cuts)
    static_ratio: float  # share of sample pairs where nothing changed
    edge_density: float  # text/UI-like fine detail, 0 (flat) upward
    silence_ratio: float | None  # share of audio below the silence floor; None = no audio
    local_motion: float = 0.0  # share of pairs with a small region changing (cursor, face)


def _cell_max(diff: Gray) -> float:
    rows, cols = _GRID
    h, w = diff.shape
    h, w = h // rows * rows, w // cols * cols
    if h == 0 or w == 0:
        return float(diff.mean())
    cells = diff[:h, :w].reshape(rows, h // rows, cols, w // cols).mean(axis=(1, 3))
    return float(cells.max())


def _edges(frame: Gray) -> float:
    dx = np.abs(np.diff(frame, axis=1)).mean() if frame.shape[1] > 1 else 0.0
    dy = np.abs(np.diff(frame, axis=0)).mean() if frame.shape[0] > 1 else 0.0
    return float(dx + dy)


def signals_from_frames(bursts: Sequence[Sequence[Gray]], fps: float) -> Signals:
    """Compute visual signals from bursts of grayscale frames (0..1) sampled at ``fps``.

    Frames are only compared inside their own burst, never across burst boundaries.
    """
    pairs = cuts = static = local = motion_n = edge_n = 0
    motion_sum = edge_sum = 0.0
    for burst in bursts:
        for index, frame in enumerate(burst):
            edge_sum += _edges(frame)
            edge_n += 1
            if index == 0:
                continue
            diff = np.abs(frame - burst[index - 1])
            change = float(diff.mean())
            pairs += 1
            if change >= _CUT_DIFF:
                cuts += 1
                continue
            motion_sum += change
            motion_n += 1
            if _cell_max(diff) > _LOCAL_CELL:
                local += 1
            elif change < _STATIC_DIFF:
                static += 1
    if pairs == 0:
        return Signals(0.0, 0.0, 0.0, edge_sum / edge_n if edge_n else 0.0, None, 0.0)
    return Signals(
        scene_rate=cuts * fps / pairs,
        motion=motion_sum / motion_n if motion_n else 0.0,
        static_ratio=static / pairs,
        edge_density=edge_sum / edge_n,
        silence_ratio=None,
        local_motion=local / pairs,
    )


def _burst_windows(win: tuple[float, float]) -> list[tuple[float, float]]:
    start, end = win
    if end - start <= _SHORT_WINDOW:
        return [(start, end)]
    centers = [start + (end - start) * (i + 0.5) / _BURSTS for i in range(_BURSTS)]
    half = _BURST_SECONDS / 2
    return [(max(start, c - half), min(end, c + half)) for c in centers]


def _grab_burst(video: Path, burst: tuple[float, float], tmp: Path, tag: str,
                settings: Settings) -> list[Gray]:
    start, end = burst
    cmd = [find_tool("ffmpeg"), "-hide_banner", "-loglevel", "error"]
    if start > 0:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", str(video), "-t", f"{max(end - start, 0.1):.3f}", "-an", "-sn", "-dn", "-vf",
            f"fps={_FPS},scale={_WIDTH}:-2,format=gray", str(tmp / f"{tag}_%03d.png")]
    run_cmd(cmd, timeout=settings.tool_timeout_s)
    frames: list[Gray] = []
    for path in sorted(tmp.glob(f"{tag}_*.png")):
        with Image.open(path) as img:
            frames.append(np.asarray(img.convert("L"), dtype=np.float32) / 255.0)
    return frames


_SILENCE = re.compile(r"silence_(start|end): (-?[0-9.]+)")


def _silence_ratio(video: Path, info: VideoInfo, win: tuple[float, float],
                   settings: Settings) -> float | None:
    if not info.has_audio:
        return None
    start, end = win
    span = min(end - start, _AUDIO_SPAN)
    cmd = [find_tool("ffmpeg"), "-hide_banner", "-nostats", "-loglevel", "info"]
    if start > 0:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", str(video), "-t", f"{span:.3f}", "-vn", "-af",
            f"silencedetect=noise={_SILENCE_FLOOR}:d=0.5", "-f", "null", "-"]
    try:
        stderr = run_cmd(cmd, timeout=settings.tool_timeout_s).stderr
    except ExtractionFailed:
        return None
    silent = 0.0
    open_at: float | None = None
    for kind, value in _SILENCE.findall(stderr):
        if kind == "start":
            open_at = max(0.0, float(value))
        elif open_at is not None:
            silent += max(0.0, float(value) - open_at)
            open_at = None
    if open_at is not None:
        silent += max(0.0, span - open_at)
    return min(1.0, silent / span) if span > 0 else None


def measure_signals(video: Path, info: VideoInfo, win: tuple[float, float],
                    settings: Settings) -> Signals:
    """Measure visual signals from a few short bursts plus the audio silence ratio."""
    silence = _silence_ratio(video, info, win, settings)
    if not info.has_video:
        return Signals(0.0, 0.0, 0.0, 0.0, silence, 0.0)
    bursts: list[list[Gray]] = []
    with tempfile.TemporaryDirectory(prefix="video-lens-sig-") as tmp:
        for index, burst in enumerate(_burst_windows(win)):
            try:
                frames = _grab_burst(video, burst, Path(tmp), f"b{index}", settings)
            except ExtractionFailed as exc:
                logger.warning("signal burst %d failed: %s", index, exc)
                continue
            if frames:
                bursts.append(frames)
    return replace(signals_from_frames(bursts, float(_FPS)), silence_ratio=silence)


def _classify(s: Signals) -> tuple[str, str]:
    detail = (f"cuts={s.scene_rate:.2f}/s static={s.static_ratio:.2f} "
              f"local_motion={s.local_motion:.2f} edges={s.edge_density:.2f}")
    if s.scene_rate >= _FAST_CUT_RATE:
        return "fast_cut", f"rapid cuts ({detail})"
    if s.static_ratio >= _SLIDES_STATIC and s.local_motion < _LOCAL_NONE:
        return "slides", f"mostly static frames with occasional changes ({detail})"
    if (s.local_motion >= _SCREEN_LOCAL_MIN and s.edge_density >= _EDGE_TEXT
            and s.static_ratio >= _SCREEN_STATIC_MIN):
        return "screen", f"idle frames with small localized motion over fine detail ({detail})"
    if s.scene_rate >= _BROADCAST_RATE:
        return "broadcast", f"moderate cut rate ({detail})"
    if s.local_motion >= _LOCAL_MOTION_MIN and s.motion < _TALKING_MAX_MOTION:
        return "talking_head", f"small localized motion, few cuts ({detail})"
    return "general", f"no strong visual signature ({detail})"


def _scale_params(base: SamplingParams, effort: str, max_frames: int | None,
                  win_duration: float) -> SamplingParams:
    if base.max_frames <= 0:
        return base
    floor = min(base.floor_interval, max(_MIN_FLOOR, win_duration / _MIN_LOOKS))
    base = replace(base, floor_interval=floor)
    if max_frames is not None:
        return replace(base, max_frames=max_frames)
    scaled = round(base.max_frames * _EFFORT[effort])
    cap = max(2, math.ceil(win_duration * _MAX_FPS))
    return replace(base, max_frames=max(1, min(scaled, cap)))


def choose_profile(info: VideoInfo, signals: Signals, requested: str, effort: str,
                   max_frames: int | None, win_duration: float) -> Profile:
    """Pick the sampling plan for a video; an explicit ``requested`` name always wins."""
    if requested != "auto" and requested not in PROFILES:
        raise InvalidArgument(
            f"unknown profile: {requested!r}",
            hint="Use 'auto' or one of: " + ", ".join(sorted(PROFILES)) + ".",
        )
    if effort not in _EFFORT:
        raise InvalidArgument(f"unknown effort: {effort!r}", hint="Use low, medium, or high.")
    if max_frames is not None and max_frames < 1:
        raise InvalidArgument("max_frames must be at least 1", hint="Omit it for the default.")
    if not info.has_video:
        return Profile("audio_only", PROFILES["audio_only"], "no video stream: audio only")
    silent = not info.has_audio or (
        signals.silence_ratio is not None and signals.silence_ratio >= SILENT_RATIO
    )
    if requested != "auto":
        name, reason = requested, f"requested by the caller: {requested}"
    else:
        name, reason = _classify(signals)
        if silent and name == "general":
            name = "silent"
    if silent:
        reason += "; silent video (no speech to transcribe)"
    return Profile(name, _scale_params(PROFILES[name], effort, max_frames, win_duration), reason)
