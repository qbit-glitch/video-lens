"""Prepare each video's inputs for every arm.

One ``video-lens`` ingest per video yields the frames and speech that arm ``video_lens``
uses (through the MCP server, which finds this cache). The control arms get the same
amount of material: ``k`` evenly spaced frames, where ``k`` is how many frames
``video-lens`` kept (at least 8), and the same transcript text.
"""
from __future__ import annotations

import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from benchmarks.vmme.data import VideoMeta
from video_lens.config import Settings
from video_lens.errors import VideoLensError
from video_lens.frames import extract_frame
from video_lens.jobs import ProgressReporter
from video_lens.models import IngestOptions
from video_lens.pipeline import ingest
from video_lens.proc import find_tool, run_cmd
from video_lens.store import Store

__all__ = ["MIN_FRAMES", "Prepared", "prepare_all", "prepare_video"]

logger = logging.getLogger(__name__)

MIN_FRAMES = 8
FRAME_WIDTH = 1024
_MARKER = "prepared.json"


@dataclass(frozen=True)
class Prepared:
    """Everything the arms need for one video."""

    video_key: str
    video_path: Path
    cache_dir: Path
    k: int
    video_lens_frames: int
    frames_dir: Path
    uniform_frames: tuple[Path, ...]
    uniform_times: tuple[float, ...]
    transcript_path: Path
    ingest_seconds: float
    speech: str
    duration: float
    video_lens_video_id: str

    def to_dict(self) -> dict[str, Any]:
        data = {k: v for k, v in self.__dict__.items()}
        for key in ("video_path", "cache_dir", "frames_dir", "transcript_path"):
            data[key] = str(data[key])
        data["uniform_frames"] = [str(p) for p in self.uniform_frames]
        data["uniform_times"] = list(self.uniform_times)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Prepared:
        return cls(
            video_key=data["video_key"], video_path=Path(data["video_path"]),
            cache_dir=Path(data["cache_dir"]), k=int(data["k"]),
            video_lens_frames=int(data["video_lens_frames"]), frames_dir=Path(data["frames_dir"]),
            uniform_frames=tuple(Path(p) for p in data["uniform_frames"]),
            uniform_times=tuple(float(t) for t in data["uniform_times"]),
            transcript_path=Path(data["transcript_path"]),
            ingest_seconds=float(data["ingest_seconds"]), speech=str(data["speech"]),
            duration=float(data["duration"]),
            video_lens_video_id=str(data["video_lens_video_id"]),
        )


def _clock(t: float) -> str:
    whole = int(t)
    return f"{whole // 3600:02d}:{whole % 3600 // 60:02d}:{whole % 60:02d}"


def _transcript_text(speech: str, segments: Any) -> str:
    if speech == "present" and segments:
        return "\n".join(f"[{_clock(s.start)}] {' '.join(s.text.split())}" for s in segments) + "\n"
    if speech == "unknown":
        return "(speech recognition was unavailable for this video)\n"
    return "(no speech detected in this video)\n"


def _neutral_copy(source: Path, work_dir: Path, settings: Settings) -> Path:
    """A copy named ``video.mp4`` in its own folder with all container metadata removed.

    The original file name carries the YouTube id and its tags can carry the title, which
    would let the video-lens arm look the video up. Streams are copied, not re-encoded.
    """
    folder = work_dir / "video"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "video.mp4"
    part = folder / "video.part.mp4"
    try:
        run_cmd([find_tool("ffmpeg"), "-hide_banner", "-loglevel", "error", "-y", "-i",
                 str(source), "-map", "0:v:0", "-map", "0:a?", "-c", "copy", "-map_metadata", "-1",
                 "-map_chapters", "-1", str(part)], timeout=settings.tool_timeout_s)
        part.replace(target)
    except VideoLensError:
        part.unlink(missing_ok=True)
        run_cmd([find_tool("ffmpeg"), "-hide_banner", "-loglevel", "error", "-y", "-i",
                 str(source), "-map", "0:v:0", "-map", "0:a?", "-c:v", "libx264", "-c:a", "aac",
                 "-map_metadata", "-1", "-map_chapters", "-1", str(target)],
                timeout=max(settings.tool_timeout_s, 1800))
    return target


def prepare_video(meta: VideoMeta, video_path: Path, work_dir: Path,
                  settings: Settings) -> Prepared:
    """Ingest with ``video-lens``, then build the uniform frames and transcript file."""
    work_dir.mkdir(parents=True, exist_ok=True)
    video_path = _neutral_copy(video_path, work_dir, settings)
    cache = work_dir / "cache"
    local = replace(settings, cache_dir=cache)
    began = time.monotonic()
    record = ingest(str(video_path), IngestOptions(), local, Store(cache), ProgressReporter())
    seconds = time.monotonic() - began
    kept = len(record.frames)
    k = max(MIN_FRAMES, kept)
    duration = record.info.duration
    frames_dir = work_dir / "uniform"
    frames_dir.mkdir(exist_ok=True)
    times = tuple((i + 0.5) * duration / k for i in range(k))
    paths: list[Path] = []
    for i, t in enumerate(times):
        out = frames_dir / f"u{i:02d}_{t:08.2f}s.jpg"
        extract_frame(video_path, t, out, FRAME_WIDTH, local)
        paths.append(out)
    # Its own folder, so a frame-only arm can never be pointed at (or list) the transcript, and
    # neither arm's folder contains video-lens's cache or the source video.
    speech_dir = work_dir / "speech"
    speech_dir.mkdir(exist_ok=True)
    transcript = speech_dir / "transcript.txt"
    transcript.write_text(_transcript_text(record.transcript.speech, record.transcript.segments),
                          encoding="utf-8")
    prepared = Prepared(
        video_key=meta.video_key, video_path=video_path, cache_dir=cache, k=k,
        video_lens_frames=kept, frames_dir=frames_dir, uniform_frames=tuple(paths),
        uniform_times=times, transcript_path=transcript, ingest_seconds=seconds,
        speech=record.transcript.speech, duration=duration, video_lens_video_id=record.video_id,
    )
    (work_dir / _MARKER).write_text(json.dumps(prepared.to_dict(), indent=1), encoding="utf-8")
    return prepared


def _reuse(work_dir: Path) -> Prepared | None:
    try:
        prepared = Prepared.from_dict(json.loads((work_dir / _MARKER).read_text(encoding="utf-8")))
    except (OSError, ValueError, KeyError):
        return None
    complete = (prepared.video_path.is_file() and prepared.transcript_path.is_file()
                and all(p.is_file() for p in prepared.uniform_frames))
    return prepared if complete else None


def prepare_all(items: list[tuple[VideoMeta, Path]], work_root: Path, settings: Settings,
                workers: int = 2) -> dict[str, Prepared]:
    """Prepare many videos; finished ones are reused and failing ones are logged and skipped."""
    def one(item: tuple[VideoMeta, Path]) -> tuple[str, Prepared | None]:
        meta, path = item
        work_dir = work_root / meta.video_key
        reused = _reuse(work_dir)
        if reused is not None:
            return meta.video_key, reused
        try:
            return meta.video_key, prepare_video(meta, path, work_dir, settings)
        except VideoLensError as exc:
            logger.warning("video %s could not be prepared: %s", meta.video_key, exc)
            return meta.video_key, None

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return {key: p for key, p in pool.map(one, items) if p is not None}
