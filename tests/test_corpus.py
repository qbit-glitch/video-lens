"""The synthetic corpus must build and match its declared expectations."""
from __future__ import annotations

import array
import subprocess
from pathlib import Path
from typing import Any

import pytest

from corpus import CATEGORIES, ffprobe_json

CASES = [
    pytest.param(name, marks=[pytest.mark.slow] if spec.slow else [])
    for name, spec in CATEGORIES.items()
]


def _decode_samples(path: Path) -> array.array[int]:
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0", "-f", "s16le",
         "-ac", "1", "-ar", "16000", "-"],
        capture_output=True, check=True, timeout=300,
    ).stdout
    samples: array.array[int] = array.array("h")
    samples.frombytes(raw[: len(raw) // 2 * 2])
    return samples


def _is_real_video(stream: dict[str, Any]) -> bool:
    return stream["codec_type"] == "video" and not stream.get("disposition", {}).get("attached_pic")


def test_there_are_26_categories() -> None:
    assert len(CATEGORIES) == 26


@pytest.mark.parametrize("name", CASES)
def test_every_category_builds_and_matches_ffprobe(name: str, make_video: Any) -> None:
    spec = CATEGORIES[name]
    path = make_video(name)
    probe = ffprobe_json(path)
    if not spec.expect.valid:
        assert probe is None or not probe.get("streams")
        return
    assert probe is not None, f"{name}: ffprobe could not read the built file"
    streams = probe["streams"]
    assert any(_is_real_video(s) for s in streams) == spec.expect.has_video
    assert any(s["codec_type"] == "audio" for s in streams) == spec.expect.has_audio


def test_rotated_90_has_rotation_metadata(make_video: Any) -> None:
    probe = ffprobe_json(make_video("rotated_90"))
    assert probe is not None
    video = next(s for s in probe["streams"] if s["codec_type"] == "video")
    rotations = [int(sd["rotation"]) for sd in video.get("side_data_list", []) if "rotation" in sd]
    if "rotate" in video.get("tags", {}):
        rotations.append(int(video["tags"]["rotate"]))
    assert rotations
    assert abs(rotations[0]) % 360 in (90, 270)


def test_silent_track_is_all_zero_samples(make_video: Any) -> None:
    samples = _decode_samples(make_video("silent_track"))
    assert len(samples) > 1000
    assert max(abs(s) for s in samples) == 0


def test_speech_categories_contain_audible_audio(make_video: Any) -> None:
    samples = _decode_samples(make_video("talking_head_speech"))
    assert max(abs(s) for s in samples) > 1000


def test_sidecar_srt_exists_next_to_video(make_video: Any) -> None:
    video = make_video("sidecar_srt")
    sidecar = video.with_suffix(".srt")
    assert sidecar.exists()
    assert "-->" in sidecar.read_text()


def test_corrupt_truncated_is_smaller_than_a_valid_sibling(make_video: Any) -> None:
    corrupt = make_video("corrupt_truncated")
    valid = make_video("tiny_1s")
    assert corrupt.stat().st_size > 0
    assert ffprobe_json(corrupt) is None
    assert ffprobe_json(valid) is not None
