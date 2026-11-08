"""Tests for the frozen data models."""
from __future__ import annotations

import json
from dataclasses import replace

import pytest

from video_lens.errors import InvalidArgument
from video_lens.models import (
    SCHEMA_VERSION,
    Frame,
    IngestOptions,
    Profile,
    SamplingParams,
    Segment,
    Transcript,
    VideoInfo,
    VideoRecord,
    Window,
)


def make_record() -> VideoRecord:
    info = VideoInfo(
        path="/tmp/v.mp4", duration=12.5, width=640, height=360, fps=30.0, rotation=90,
        has_video=True, has_audio=True, is_vfr=False, is_audio_only=False,
        video_codec="h264", audio_codec="aac", title="T", uploader=None,
        embedded_subtitle_langs=("en", "fr"),
    )
    params = SamplingParams(0.3, 10.0, 120, 1024, 0.05, False, True)
    return VideoRecord(
        video_id="abc123abc123", source="https://example.com/v", options_fp="fp",
        info=info, profile=Profile("general", params, "default"),
        frames=(
            Frame(0, 0.0, "/tmp/f0.jpg", "first", 1.0),
            Frame(1, 5.0, "/tmp/f1.jpg", "scene", 0.4),
        ),
        transcript=Transcript("en", "faster-whisper", "present", (Segment(0.0, 2.0, "hello"),)),
        warnings=("w1",), created_at=1.0, schema=SCHEMA_VERSION,
    )


def test_record_round_trips_through_dict() -> None:
    rec = make_record()
    restored = VideoRecord.from_dict(json.loads(json.dumps(rec.to_dict())))
    assert restored == rec
    assert isinstance(restored.frames, tuple)
    assert isinstance(restored.info.embedded_subtitle_langs, tuple)
    assert isinstance(restored.transcript.segments[0], Segment)


def test_window_resolve_clamps_and_rejects_inverted() -> None:
    assert Window(None, 99).resolve(10) == (0.0, 10.0)
    assert Window(-5, None).resolve(10) == (0.0, 10.0)
    assert Window(2, 4).resolve(10) == (2.0, 4.0)
    with pytest.raises(InvalidArgument):
        Window(5, 5).resolve(10)
    with pytest.raises(InvalidArgument):
        Window(20, 30).resolve(10)


def test_options_fingerprint_changes_with_any_field() -> None:
    base = IngestOptions()
    assert base.fingerprint() == IngestOptions().fingerprint()
    variants = [
        replace(base, window=Window(1, 2)),
        replace(base, profile="slides"),
        replace(base, max_frames=10),
        replace(base, transcribe=False),
        replace(base, langs=("en",)),
        replace(base, effort="high"),
        replace(base, cookies_from_browser="firefox"),
    ]
    fps = {v.fingerprint() for v in variants} | {base.fingerprint()}
    assert len(fps) == len(variants) + 1
