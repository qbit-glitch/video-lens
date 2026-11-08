"""Frozen data models shared by every stage of the pipeline.

All models serialize to plain JSON-safe dicts with ``to_dict`` and rebuild with
``from_dict`` (tuples and nested dataclasses are restored from the type hints).
"""
from __future__ import annotations

import hashlib
import json
import types
from dataclasses import dataclass, field, fields, is_dataclass
from typing import Any, Self, Union, get_args, get_origin, get_type_hints

from video_lens.errors import InvalidArgument

__all__ = [
    "SCHEMA_VERSION",
    "Frame",
    "IngestOptions",
    "Profile",
    "SamplingParams",
    "Segment",
    "Transcript",
    "VideoInfo",
    "VideoRecord",
    "Window",
]

SCHEMA_VERSION = 1


def _to_plain(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: _to_plain(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, (tuple, list)):
        return [_to_plain(v) for v in value]
    return value


def _build(tp: Any, value: Any) -> Any:
    if value is None:
        return None
    origin = get_origin(tp)
    if origin in (Union, types.UnionType):
        options = [a for a in get_args(tp) if a is not type(None)]
        return _build(options[0], value) if len(options) == 1 else value
    if origin is tuple:
        return tuple(_build(get_args(tp)[0], v) for v in value)
    if isinstance(tp, type) and is_dataclass(tp):
        return tp.from_dict(value)  # type: ignore[attr-defined]
    return value


class _Model:
    """Mixin giving dataclasses JSON-safe ``to_dict`` / ``from_dict``."""

    def to_dict(self) -> dict[str, Any]:
        plain: dict[str, Any] = _to_plain(self)
        return plain

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        hints = get_type_hints(cls)
        kwargs = {f.name: _build(hints[f.name], data[f.name]) for f in fields(cls)  # type: ignore[arg-type]
                  if f.name in data}
        return cls(**kwargs)


@dataclass(frozen=True)
class VideoInfo(_Model):
    """Facts about one media file, from ffprobe."""

    path: str
    duration: float
    width: int
    height: int
    fps: float
    rotation: int
    has_video: bool
    has_audio: bool
    is_vfr: bool
    is_audio_only: bool
    video_codec: str | None
    audio_codec: str | None
    title: str | None
    uploader: str | None
    embedded_subtitle_langs: tuple[str, ...]
    sar: float = 1.0
    audio_tracks: int = 0


@dataclass(frozen=True)
class Frame(_Model):
    """One extracted frame; ``kind`` is scene|floor|anchor|first|last."""

    index: int
    t: float
    path: str
    kind: str
    score: float


@dataclass(frozen=True)
class Segment(_Model):
    """One timed piece of speech."""

    start: float
    end: float
    text: str
    speaker: str | None = None


@dataclass(frozen=True)
class Transcript(_Model):
    """Speech for a video; ``speech`` is present|none|unknown."""

    language: str | None
    source: str
    speech: str
    segments: tuple[Segment, ...]


@dataclass(frozen=True)
class SamplingParams(_Model):
    """How densely to sample frames; one set per content profile."""

    scene_threshold: float
    floor_interval: float
    max_frames: int
    frame_width: int
    dedup_threshold: float
    adaptive: bool
    text_anchors: bool


@dataclass(frozen=True)
class Profile(_Model):
    """A named sampling plan plus why it was chosen."""

    name: str
    params: SamplingParams
    reason: str


@dataclass(frozen=True)
class Window(_Model):
    """Optional ``[start, end]`` slice of a video, in seconds."""

    start: float | None
    end: float | None

    def resolve(self, duration: float) -> tuple[float, float]:
        """Clamp to ``[0, duration]``; raise if the result is empty."""
        start = max(0.0, float(self.start)) if self.start is not None else 0.0
        end = min(float(duration), float(self.end)) if self.end is not None else float(duration)
        if start >= end:
            raise InvalidArgument(
                f"empty window: start={self.start} end={self.end} for a {duration:.1f}s video",
                hint="Use 0 <= start < end <= duration.",
            )
        return (start, end)


@dataclass(frozen=True)
class IngestOptions(_Model):
    """Everything that changes what ingest produces (the cache key)."""

    window: Window = field(default_factory=lambda: Window(None, None))
    profile: str = "auto"
    max_frames: int | None = None
    transcribe: bool = True
    langs: tuple[str, ...] = ()
    effort: str = "medium"
    cookies_from_browser: str | None = None

    def fingerprint(self) -> str:
        """Stable short hash of all fields."""
        blob = json.dumps(self.to_dict(), sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]


@dataclass(frozen=True)
class VideoRecord(_Model):
    """A fully ingested video, persisted as ``record.json``."""

    video_id: str
    source: str
    options_fp: str
    info: VideoInfo
    profile: Profile
    frames: tuple[Frame, ...]
    transcript: Transcript
    warnings: tuple[str, ...]
    created_at: float
    schema: int
