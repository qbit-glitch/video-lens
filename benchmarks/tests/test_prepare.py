"""Tests for preparing the arm inputs of one video."""
from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from benchmarks.vmme.data import Question, VideoMeta
from benchmarks.vmme.prepare import Prepared, prepare_all, prepare_video
from video_lens.config import Settings
from video_lens.models import Segment, Transcript, VideoRecord
from video_lens.pipeline import ingest as real_ingest

TARGET = "benchmarks.vmme.prepare.ingest"


def patch_record(monkeypatch: pytest.MonkeyPatch,
                 change: Callable[[VideoRecord], VideoRecord]) -> None:
    """Make the benchmark's ingest return a modified copy of the real record."""
    def patched(*args: Any, **kwargs: Any) -> VideoRecord:
        return change(real_ingest(*args, **kwargs))

    monkeypatch.setattr(TARGET, patched)


def meta(key: str = "001") -> VideoMeta:
    q = Question(f"{key}-1", key, f"yt{key}", "Counting Problem", "Q?", ("A. a", "B. b"), "A")
    return VideoMeta(key, f"yt{key}", "https://youtu.be/x", "Knowledge", "x", "medium", (q,))


def test_k_equals_video_lens_frames_with_a_floor_of_eight(tiny_clip: Path, tmp_path: Path,
                                                          settings: Settings) -> None:
    p = prepare_video(meta(), tiny_clip, tmp_path / "w", settings)
    assert p.k >= 8
    assert p.k == max(8, p.video_lens_frames)
    assert len(p.uniform_frames) == p.k


def test_k_follows_video_lens_when_it_keeps_more_than_eight(
    tiny_clip: Path, tmp_path: Path, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    patch_record(monkeypatch, lambda r: replace(r, frames=tuple(r.frames[0] for _ in range(12))))
    p = prepare_video(meta(), tiny_clip, tmp_path / "w", settings)
    assert (p.video_lens_frames, p.k) == (12, 12)


def test_uniform_frames_are_evenly_spaced_and_exist(tiny_clip: Path, tmp_path: Path,
                                                    settings: Settings) -> None:
    p = prepare_video(meta(), tiny_clip, tmp_path / "w", settings)
    assert all(f.is_file() and f.stat().st_size > 0 for f in p.uniform_frames)
    expected = [(i + 0.5) * p.duration / p.k for i in range(p.k)]
    assert list(p.uniform_times) == pytest.approx(expected)
    assert [f.name[:2] for f in p.uniform_frames] == [f"u{i:02d}"[:2] for i in range(p.k)]
    assert sorted(f.name for f in p.uniform_frames) == [f.name for f in p.uniform_frames]


def test_transcript_note_when_there_is_no_speech(tiny_clip: Path, tmp_path: Path,
                                                 settings: Settings) -> None:
    p = prepare_video(meta(), tiny_clip, tmp_path / "w", settings)
    assert p.speech == "none"
    assert "no speech" in p.transcript_path.read_text().lower()


def test_transcript_lines_have_timestamps_when_speech_is_present(
    tiny_clip: Path, tmp_path: Path, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    spoken = Transcript("en", "fake", "present", (Segment(3661.0, 3663.0, "hello   there"),))
    patch_record(monkeypatch, lambda r: replace(r, transcript=spoken))
    p = prepare_video(meta(), tiny_clip, tmp_path / "w", settings)
    assert p.transcript_path.read_text().strip() == "[01:01:01] hello there"


def test_each_arm_input_folder_holds_only_its_own_files(tiny_clip: Path, tmp_path: Path,
                                                        settings: Settings) -> None:
    p = prepare_video(meta(), tiny_clip, tmp_path / "w", settings)
    assert {f.suffix for f in p.frames_dir.iterdir()} == {".jpg"}
    assert [f.name for f in p.transcript_path.parent.iterdir()] == ["transcript.txt"]
    assert p.cache_dir not in p.frames_dir.parents and p.cache_dir not in p.transcript_path.parents


def test_ingest_seconds_is_recorded(tiny_clip: Path, tmp_path: Path, settings: Settings) -> None:
    assert prepare_video(meta(), tiny_clip, tmp_path / "w", settings).ingest_seconds > 0


def test_prepared_round_trips_through_json(tiny_clip: Path, tmp_path: Path,
                                           settings: Settings) -> None:
    p = prepare_video(meta(), tiny_clip, tmp_path / "w", settings)
    again = Prepared.from_dict(json.loads(json.dumps(p.to_dict())))
    assert again == p and isinstance(again.uniform_frames[0], Path)


def test_prepare_all_reuses_existing_prepared_json(tiny_clip: Path, tmp_path: Path,
                                                   settings: Settings,
                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    items = [(meta("001"), tiny_clip), (meta("002"), tiny_clip)]
    first = prepare_all(items, tmp_path / "root", settings, workers=2)
    assert set(first) == {"001", "002"}
    monkeypatch.setattr(TARGET, lambda *a, **k: pytest.fail("re-ingested"))
    second = prepare_all(items, tmp_path / "root", settings, workers=2)
    assert second == first


def test_prepare_all_skips_a_failing_video_and_keeps_the_rest(
    tiny_clip: Path, tmp_path: Path, settings: Settings
) -> None:
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    got = prepare_all([(meta("001"), tiny_clip), (meta("002"), bad)], tmp_path / "r", settings)
    assert set(got) == {"001"}


def test_the_video_is_given_a_neutral_name_in_its_own_folder_with_tags_stripped(
    tmp_path: Path, settings: Settings
) -> None:
    import subprocess
    tagged = tmp_path / "ytSECRETID.mp4"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc2=s=160x90:r=10:d=2", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-metadata", "title=Leaky Title About Dogs", "-metadata",
                    "comment=youtube.com/watch?v=ytSECRETID", str(tagged)],
                   check=True, timeout=60)  # noqa: S603, S607
    p = prepare_video(meta("007"), tagged, tmp_path / "w", settings)
    assert p.video_path.name == "video.mp4" and "SECRETID" not in str(p.video_path)
    assert [f.name for f in p.video_path.parent.iterdir()] == ["video.mp4"]
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format_tags", "-of",
                            "json", str(p.video_path)], capture_output=True, text=True,
                           check=True, timeout=60)  # noqa: S603, S607
    assert "Leaky" not in probe.stdout and "SECRETID" not in probe.stdout
    # the neutral copy is what video-lens ingested, so the arm needs no new ingest later
    assert p.video_lens_video_id
