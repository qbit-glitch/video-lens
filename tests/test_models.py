"""Tests for the frozen data models."""
from __future__ import annotations

import json
from dataclasses import replace

import pytest

from factories import make_record
from video_lens.errors import InvalidArgument
from video_lens.models import IngestOptions, Segment, VideoRecord, Window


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
