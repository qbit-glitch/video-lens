"""Test data builders shared across test modules."""
from __future__ import annotations

from video_lens.models import (
    SCHEMA_VERSION,
    Frame,
    Profile,
    SamplingParams,
    Segment,
    Transcript,
    VideoInfo,
    VideoRecord,
)


def make_info(**overrides: object) -> VideoInfo:
    """A plausible 12.5 s landscape video with speech."""
    base: dict[str, object] = {
        "path": "/tmp/v.mp4", "duration": 12.5, "width": 640, "height": 360, "fps": 30.0,
        "rotation": 0, "has_video": True, "has_audio": True, "is_vfr": False,
        "is_audio_only": False, "video_codec": "h264", "audio_codec": "aac", "title": "T",
        "uploader": None, "embedded_subtitle_langs": ("en", "fr"), "sar": 1.0,
        "audio_tracks": 1,
    }
    base.update(overrides)
    return VideoInfo(**base)  # type: ignore[arg-type]


def make_record(video_id: str = "abc123abc123", **overrides: object) -> VideoRecord:
    """A complete record with two frames and one transcript segment."""
    params = SamplingParams(0.3, 10.0, 120, 1024, 0.05, False, True)
    base: dict[str, object] = {
        "video_id": video_id,
        "source": "https://example.com/v",
        "options_fp": "fp",
        "info": make_info(rotation=90),
        "profile": Profile("general", params, "default"),
        "frames": (
            Frame(0, 0.0, "/tmp/f0.jpg", "first", 1.0),
            Frame(1, 5.0, "/tmp/f1.jpg", "scene", 0.4),
        ),
        "transcript": Transcript("en", "faster-whisper", "present", (Segment(0.0, 2.0, "hello"),)),
        "warnings": ("w1",),
        "created_at": 1.0,
        "schema": SCHEMA_VERSION,
    }
    base.update(overrides)
    return VideoRecord(**base)  # type: ignore[arg-type]
