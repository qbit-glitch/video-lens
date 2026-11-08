"""Tests for duration probing and video selection."""
from __future__ import annotations

import json
from pathlib import Path

from benchmarks.vmme.data import Question, VideoMeta
from benchmarks.vmme.select import choose_range, fetch_durations, select_videos


def video(key: str, cls: str = "medium") -> VideoMeta:
    q = Question(f"{key}-1", key, f"yt{key}", "Counting Problem", "Q?", ("A. a", "B. b"), "A")
    return VideoMeta(key, f"yt{key}", f"https://youtu.be/yt{key}", "Knowledge", "x", cls, (q,))


def test_durations_are_cached_and_not_refetched(tmp_path: Path) -> None:
    calls: list[str] = []

    def extractor(url: str) -> float | None:
        calls.append(url)
        return 300.0

    videos = [video("001"), video("002")]
    cache = tmp_path / "d.json"
    first = fetch_durations(videos, cache, extractor=extractor, workers=2)
    assert first == {"001": 300.0, "002": 300.0} and len(calls) == 2
    second = fetch_durations(videos, cache, extractor=extractor, workers=2)
    assert second == first and len(calls) == 2


def test_extractor_exception_is_a_recorded_failure_not_a_crash(tmp_path: Path) -> None:
    def extractor(url: str) -> float | None:
        if "002" in url:
            raise RuntimeError("Video unavailable")
        return 280.0

    cache = tmp_path / "d.json"
    got = fetch_durations([video("001"), video("002")], cache, extractor=extractor)
    assert got == {"001": 280.0}
    assert "002" in json.loads(cache.read_text())["failed"]


def test_select_by_range_and_class_records_every_exclusion_reason() -> None:
    vids = [video("001"), video("002"), video("003"), video("004"), video("005", "long")]
    durations = {"001": 300.0, "002": 100.0, "003": 900.0, "005": 300.0}
    sel = select_videos(vids, durations, 270, 330)
    assert [v.video_key for v in sel.selected] == ["001"]
    assert sel.excluded == {"002": "outside range", "003": "outside range",
                            "004": "duration unknown", "005": "wrong class"}


def test_unknown_duration_is_excluded_not_guessed() -> None:
    sel = select_videos([video("001")], {}, 0, 10_000)
    assert sel.selected == () and sel.excluded == {"001": "duration unknown"}


def test_choose_range_widens_only_when_too_few() -> None:
    vids = [video(f"{i:03d}") for i in range(40)]
    narrow = {v.video_key: 300.0 for v in vids}
    assert choose_range(vids, narrow, minimum=30) == (270, 330)
    wide = {v.video_key: (300.0 if i < 10 else 250.0) for i, v in enumerate(vids)}
    assert choose_range(vids, wide, minimum=30) == (240, 360)
    sparse = {v.video_key: 300.0 for v in vids[:5]}
    assert choose_range(vids, sparse, minimum=30) == (240, 360)
