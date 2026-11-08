"""Tests for scene detection, time planning, and frame extraction."""
from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

import video_lens.frames as frames_module
from corpus import CATEGORIES
from video_lens.config import Settings
from video_lens.errors import ExtractionFailed, NoVideoStream
from video_lens.frames import detect_scene_times, extract_frames, plan_times
from video_lens.models import SamplingParams, Window
from video_lens.probe import display_size, probe_file

MakeVideo = Callable[[str], Path]
NAME = re.compile(r"^frame_\d{4}_\d{2}-\d{2}-\d{2}\.\d{3}\.jpg$")


def _params(**kw: object) -> SamplingParams:
    base: dict[str, object] = {"scene_threshold": 0.3, "floor_interval": 10.0, "max_frames": 120,
                               "frame_width": 640, "dedup_threshold": 0.05, "adaptive": False,
                               "text_anchors": False}
    base.update(kw)
    return SamplingParams(**base)  # type: ignore[arg-type]


def _run(make_video: MakeVideo, settings: Settings, name: str, outdir: Path,
         params: SamplingParams | None = None):  # type: ignore[no-untyped-def]
    video = make_video(name)
    info = probe_file(video, settings)
    win = Window(None, None).resolve(info.duration)
    return info, extract_frames(video, outdir, info, params or _params(), win, settings)


def test_plan_times_always_has_first_last_and_floor_gaps() -> None:
    times = plan_times([(10.0, 0.5)], (0.0, 100.0), _params(floor_interval=30.0))
    ts = [t for t, _k, _s in times]
    kinds = {k for _t, k, _s in times}
    assert ts == sorted(ts)
    assert times[0][:2] == (0.0, "first")
    assert times[-1][1] == "last" and times[-1][0] == pytest.approx(99.75)
    assert {"scene", "floor"} <= kinds
    assert max(b - a for a, b in zip(ts, ts[1:], strict=False)) <= 30.0 + 1e-6


def test_plan_times_zero_budget_returns_empty() -> None:
    assert plan_times([(5.0, 0.9)], (0.0, 60.0), _params(max_frames=0)) == []


def test_plan_times_window_limits_times_and_keeps_anchors() -> None:
    times = plan_times([(5.0, 0.9), (25.0, 0.4), (45.0, 0.9)], (20.0, 40.0), _params(),
                       anchors=(30.0, 99.0))
    ts = [t for t, _k, _s in times]
    assert all(20.0 <= t <= 40.0 for t in ts)
    assert 25.0 in ts
    assert any(k == "anchor" and t == 30.0 for t, k, _s in times)


def test_plan_times_merges_near_duplicate_times() -> None:
    times = plan_times([(10.0, 0.4), (10.1, 0.9)], (0.0, 30.0), _params())
    near = [t for t, _k, _s in times if 9.9 <= t <= 10.3]
    assert len(near) == 1


def test_scene_detection_finds_cuts_in_fast_cut(make_video: MakeVideo, settings: Settings) -> None:
    video = make_video("fast_cut")
    cuts = detect_scene_times(video, (0.0, 6.0), 0.3, settings)
    assert len(cuts) >= 8
    assert [t for t, _s in cuts] == sorted(t for t, _s in cuts)
    assert all(0.0 < s <= 1.0 for _t, s in cuts)


def test_scene_detection_respects_window_and_uses_source_clock(make_video: MakeVideo,
                                                               settings: Settings) -> None:
    cuts = detect_scene_times(make_video("fast_cut"), (3.0, 6.0), 0.3, settings)
    assert cuts
    assert all(t >= 3.0 for t, _s in cuts)
    assert any(abs(t - 3.5) < 0.2 for t, _s in cuts)


def test_vfr_scene_times_match_known_cut_times(make_video: MakeVideo, settings: Settings) -> None:
    cuts = [t for t, _s in detect_scene_times(make_video("vfr"), (0.0, 6.0), 0.3, settings)]
    for known in (2.0, 4.0):
        assert any(abs(t - known) <= 0.16 for t in cuts), (known, cuts)


def test_slides_static_yields_one_frame_per_slide_not_per_second(make_video: MakeVideo,
                                                                  settings: Settings,
                                                                  tmp_path: Path) -> None:
    params = _params(scene_threshold=0.08, floor_interval=30.0, dedup_threshold=0.02)
    _info, frames = _run(make_video, settings, "slides_static", tmp_path / "f", params)
    assert 3 <= len(frames) <= 6
    for cut in (5.0, 10.0):
        assert any(abs(f.t - cut) <= 0.5 for f in frames), (cut, [f.t for f in frames])


def test_rotated_90_frames_are_upright_with_display_dimensions(make_video: MakeVideo,
                                                               settings: Settings,
                                                               tmp_path: Path) -> None:
    info, frames = _run(make_video, settings, "rotated_90", tmp_path / "f",
                        _params(frame_width=100))
    assert display_size(info) == (180, 320)
    with Image.open(frames[0].path) as img:
        w, h = img.size
    assert w <= 100 and h > w
    assert abs(w / h - 180 / 320) < 0.03


def test_anamorphic_frames_are_unsqueezed(make_video: MakeVideo, settings: Settings,
                                          tmp_path: Path) -> None:
    _info, frames = _run(make_video, settings, "anamorphic_sar", tmp_path / "f",
                         _params(frame_width=1024))
    with Image.open(frames[0].path) as img:
        assert img.size == (320, 90)


def test_tiny_1s_video_returns_at_least_first_frame(make_video: MakeVideo, settings: Settings,
                                                    tmp_path: Path) -> None:
    _info, frames = _run(make_video, settings, "tiny_1s", tmp_path / "f")
    assert frames and frames[0].kind == "first" and frames[0].t == 0.0


def test_frames_are_named_indexed_and_decodable(make_video: MakeVideo, settings: Settings,
                                                tmp_path: Path) -> None:
    out = tmp_path / "f"
    _info, frames = _run(make_video, settings, "fast_cut", out)
    assert [f.index for f in frames] == list(range(len(frames)))
    assert all(NAME.match(Path(f.path).name) for f in frames)
    assert sorted(p.name for p in out.glob("*.jpg")) == sorted(Path(f.path).name for f in frames)
    assert not (out / "_cand").exists()
    for f in frames:
        with Image.open(f.path) as img:
            img.verify()


def test_window_limits_extracted_frame_times(make_video: MakeVideo, settings: Settings,
                                             tmp_path: Path) -> None:
    video = make_video("fast_cut")
    info = probe_file(video, settings)
    frames = extract_frames(video, tmp_path / "f", info, _params(), (2.0, 4.0), settings)
    assert frames and all(2.0 <= f.t <= 4.0 for f in frames)


def test_one_bad_frame_does_not_abort(make_video: MakeVideo, settings: Settings, tmp_path: Path,
                                      monkeypatch: pytest.MonkeyPatch) -> None:
    real = frames_module.extract_frame
    calls = {"n": 0}

    def flaky(video: Path, t: float, out: Path, width: int, s: Settings) -> None:
        calls["n"] += 1
        if calls["n"] == 2:
            raise ExtractionFailed("boom")
        real(video, t, out, width, s)

    monkeypatch.setattr(frames_module, "extract_frame", flaky)
    _info, frames = _run(make_video, settings, "fast_cut", tmp_path / "f")
    assert len(frames) >= 5
    assert [f.index for f in frames] == list(range(len(frames)))


def test_all_frames_failing_raises(make_video: MakeVideo, settings: Settings, tmp_path: Path,
                                   monkeypatch: pytest.MonkeyPatch) -> None:
    def always_fail(*_a: object, **_k: object) -> None:
        raise ExtractionFailed("boom")

    monkeypatch.setattr(frames_module, "extract_frame", always_fail)
    with pytest.raises(ExtractionFailed):
        _run(make_video, settings, "tiny_1s", tmp_path / "f")


def test_cap_evenly_picks_evenly_spaced_items_including_ends() -> None:
    items = list(range(10))
    assert frames_module.cap_evenly(items, 4) == [0, 3, 6, 9]
    assert frames_module.cap_evenly(items, 1) == [0]
    assert frames_module.cap_evenly(items, 10) == items
    assert frames_module.cap_evenly(items, 99) == items
    assert frames_module.cap_evenly([], 3) == []


def test_extract_frames_caps_to_budget_keeping_first_and_last(make_video: MakeVideo,
                                                              settings: Settings,
                                                              tmp_path: Path) -> None:
    params = _params(max_frames=5, dedup_threshold=0.0)
    _info, frames = _run(make_video, settings, "fast_cut", tmp_path / "f", params)
    assert len(frames) == 5
    assert frames[0].kind == "first"
    assert frames[-1].t > 4.0
    assert [f.t for f in frames] == sorted(f.t for f in frames)


def test_audio_only_input_raises_no_video_stream(make_video: MakeVideo, settings: Settings,
                                                 tmp_path: Path) -> None:
    with pytest.raises(NoVideoStream):
        _run(make_video, settings, "wav_no_video", tmp_path / "f")


VIDEO_CATEGORIES = [
    pytest.param(n, marks=[pytest.mark.slow] if s.slow else [])
    for n, s in CATEGORIES.items() if s.expect.valid and s.expect.has_video
]


@pytest.mark.parametrize("name", VIDEO_CATEGORIES)
def test_every_video_category_yields_decodable_frames(name: str, make_video: MakeVideo,
                                                      settings: Settings, tmp_path: Path) -> None:
    spec = CATEGORIES[name].expect
    _info, frames = _run(make_video, settings, name, tmp_path / "f")
    assert spec.min_frames <= len(frames) <= spec.max_frames, [f.t for f in frames]
    for f in frames:
        with Image.open(f.path) as img:
            assert img.size[0] <= 640
            img.verify()


def test_a_stopped_extraction_does_not_wait_for_every_queued_frame(
    make_video: MakeVideo, settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import time

    class Stop(Exception):
        pass

    real = frames_module.extract_frame
    calls: list[int] = []

    def slow(*args: Any, **kwargs: Any) -> None:
        calls.append(1)
        time.sleep(0.15)
        real(*args, **kwargs)

    monkeypatch.setattr(frames_module, "extract_frame", slow)
    video = make_video("fast_cut")
    info = probe_file(video, settings)
    win = (0.0, info.duration)
    params = _params(dedup_threshold=0.0)
    planned = len(plan_times(detect_scene_times(video, win, params.scene_threshold, settings),
                             win, params))

    def stop(_fraction: float) -> None:
        raise Stop

    with pytest.raises(Stop):
        extract_frames(video, tmp_path / "f", info, params, win, settings, progress=stop)
    assert 0 < len(calls) < planned


@pytest.mark.parametrize("fraction", [0.97, 1.0])
def test_a_time_after_the_last_frame_returns_the_last_frame(
    make_video: MakeVideo, settings: Settings, tmp_path: Path, fraction: float
) -> None:
    """The container duration can exceed the last frame's timestamp; the end must work."""
    from video_lens.dedup import distance, signature

    video = make_video("tiny_1s")  # 10 fps, 1.0 s: the last frame starts at 0.9 s
    info = probe_file(video, settings)
    late, last = tmp_path / "late.jpg", tmp_path / "last.jpg"
    frames_module.extract_frame(video, info.duration * fraction, late, 160, settings)
    frames_module.extract_frame(video, 0.9, last, 160, settings)
    assert late.stat().st_size > 0
    assert distance(signature(str(late)), signature(str(last))) < 0.01


def test_extraction_beyond_the_end_of_a_broken_request_still_fails_cleanly(
    make_video: MakeVideo, settings: Settings, tmp_path: Path
) -> None:
    video = make_video("not_a_video")
    with pytest.raises(ExtractionFailed):
        frames_module.extract_frame(video, 0.5, tmp_path / "x.jpg", 160, settings)
