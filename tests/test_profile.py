"""Tests for content profiles: signal measurement and profile choice."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from factories import make_info
from video_lens.config import Settings
from video_lens.errors import InvalidArgument
from video_lens.models import Window
from video_lens.probe import probe_file
from video_lens.profile import (
    PROFILES,
    Signals,
    choose_profile,
    measure_signals,
    signals_from_frames,
)

MakeVideo = Callable[[str], Path]
H, W = 54, 96


def solid(v: float) -> np.ndarray:
    return np.full((H, W), v, dtype=np.float32)


def with_block(base: float, x: int, size: int = 4, level: float = 1.0) -> np.ndarray:
    frame = solid(base)
    frame[20 : 20 + size, x : x + size] = level
    return frame


def sig(**kw: float | None) -> Signals:
    base: dict[str, float | None] = {
        "scene_rate": 0.0, "motion": 0.01, "static_ratio": 0.5, "edge_density": 0.02,
        "silence_ratio": 0.1, "local_motion": 0.0,
    }
    base.update(kw)
    return Signals(**base)  # type: ignore[arg-type]


def test_static_frames_are_static() -> None:
    s = signals_from_frames([[solid(0.4)] * 20], fps=4.0)
    assert s.static_ratio == pytest.approx(1.0)
    assert s.scene_rate == 0.0
    assert s.local_motion == 0.0


def test_hard_cuts_raise_scene_rate() -> None:
    frames = [solid(0.1 if i % 2 == 0 else 0.9) for i in range(20)]
    assert signals_from_frames([frames], fps=4.0).scene_rate == pytest.approx(4.0)


def test_cursor_motion_is_local_not_a_cut() -> None:
    frames = [with_block(0.2, 4 + 3 * i) for i in range(20)]  # bright cursor, dark page
    s = signals_from_frames([frames], fps=4.0)
    assert s.scene_rate == 0.0
    assert s.local_motion >= 0.8
    assert s.static_ratio <= 0.2


def test_edge_density_higher_for_grid_than_flat() -> None:
    grid = solid(0.9)
    grid[:, ::4] = 0.2
    grid[::5, :] = 0.2
    flat = signals_from_frames([[solid(0.9)] * 3], fps=4.0)
    textured = signals_from_frames([[grid] * 3], fps=4.0)
    assert textured.edge_density > flat.edge_density + 0.05


def test_bursts_are_not_compared_across_boundaries() -> None:
    s = signals_from_frames([[solid(0.0)] * 5, [solid(1.0)] * 5], fps=4.0)
    assert s.scene_rate == 0.0
    assert s.static_ratio == pytest.approx(1.0)


def test_no_frames_gives_neutral_signals() -> None:
    s = signals_from_frames([], fps=4.0)
    assert (s.scene_rate, s.static_ratio, s.local_motion) == (0.0, 0.0, 0.0)


def test_audio_only_profile_has_zero_frames() -> None:
    info = make_info(has_video=False, is_audio_only=True, width=0, height=0)
    profile = choose_profile(info, sig(silence_ratio=None), "auto", "medium", None, 100.0)
    assert profile.name == "audio_only"
    assert profile.params.max_frames == 0


def test_hand_built_signals_pick_expected_profiles() -> None:
    info = make_info()

    def name(**kw: float | None) -> str:
        return choose_profile(info, sig(**kw), "auto", "medium", None, 3600.0).name

    assert name(scene_rate=1.2, static_ratio=0.1) == "fast_cut"
    assert name(scene_rate=0.05, static_ratio=0.97, local_motion=0.0) == "slides"
    assert name(scene_rate=0.02, static_ratio=0.5, local_motion=0.4, edge_density=0.2) == "screen"
    assert name(scene_rate=0.2, static_ratio=0.1, local_motion=0.1) == "broadcast"
    assert name(scene_rate=0.01, static_ratio=0.2, local_motion=0.9, edge_density=0.01) \
        == "talking_head"
    assert name() == "general"


def test_natural_camera_footage_is_not_mistaken_for_a_screen_recording() -> None:
    """Measured on a real handheld YouTube clip: detailed (edges) but never still."""
    info = make_info()
    real = sig(scene_rate=0.05, motion=0.0567, static_ratio=0.0, local_motion=0.99,
               edge_density=0.119, silence_ratio=0.0)
    profile = choose_profile(info, real, "auto", "medium", None, 19.0)
    assert profile.name == "general"
    assert profile.params.text_anchors is False


def test_idle_text_heavy_screen_with_sparse_activity_is_a_screen() -> None:
    quiet_screen = sig(scene_rate=0.02, motion=0.0004, static_ratio=0.66, local_motion=0.33,
                       edge_density=0.049)
    assert choose_profile(make_info(), quiet_screen, "auto", "medium", None, 300.0).name == "screen"


def test_talking_head_needs_small_global_motion() -> None:
    steady = sig(scene_rate=0.0, motion=0.0075, static_ratio=0.08, local_motion=0.92,
                 edge_density=0.007)
    restless = sig(scene_rate=0.0, motion=0.08, static_ratio=0.0, local_motion=0.95,
                   edge_density=0.007)
    assert choose_profile(make_info(), steady, "auto", "medium", None, 300.0).name == "talking_head"
    assert choose_profile(make_info(), restless, "auto", "medium", None, 300.0).name == "general"


def test_silent_video_marks_silent_in_reason() -> None:
    info = make_info(has_audio=False, audio_tracks=0)
    profile = choose_profile(info, sig(silence_ratio=None), "auto", "medium", None, 3600.0)
    assert "silent" in profile.reason.lower()
    quiet = choose_profile(make_info(), sig(silence_ratio=1.0), "auto", "medium", None, 3600.0)
    assert "silent" in quiet.reason.lower()
    assert quiet.name == "silent"  # nothing visually distinctive, so the silent profile applies


def test_explicit_profile_overrides_auto() -> None:
    profile = choose_profile(make_info(), sig(scene_rate=2.0), "screen", "medium", None, 3600.0)
    assert profile.name == "screen"
    assert profile.params.frame_width == PROFILES["screen"].frame_width
    assert "requested" in profile.reason.lower()


def test_unknown_profile_and_effort_raise_invalid_argument() -> None:
    with pytest.raises(InvalidArgument):
        choose_profile(make_info(), sig(), "cinematic", "medium", None, 100.0)
    with pytest.raises(InvalidArgument):
        choose_profile(make_info(), sig(), "auto", "extreme", None, 100.0)
    with pytest.raises(InvalidArgument):
        choose_profile(make_info(), sig(), "auto", "medium", 0, 100.0)


def test_effort_scales_max_frames() -> None:
    def frames(effort: str) -> int:
        return choose_profile(make_info(), sig(), "general", effort, None, 3600.0).params.max_frames

    base = PROFILES["general"].max_frames
    assert frames("medium") == base
    assert frames("low") == round(base * 0.4)
    assert frames("high") == base * 2


def test_max_frames_override_wins() -> None:
    profile = choose_profile(make_info(), sig(), "general", "high", 7, 3600.0)
    assert profile.params.max_frames == 7


def test_short_window_caps_frames_by_duration() -> None:
    profile = choose_profile(make_info(), sig(), "general", "medium", None, 10.0)
    assert profile.params.max_frames == 20  # at most two frames per second


def test_short_windows_get_a_denser_time_floor() -> None:
    """A 19 s clip should not be sampled once per 10 s; an hour-long video should be."""
    def floor(duration: float, name: str = "general") -> float:
        profile = choose_profile(make_info(), sig(), name, "medium", None, duration)
        return profile.params.floor_interval

    assert floor(19.0) == pytest.approx(19.0 / 8)
    assert floor(3600.0) == PROFILES["general"].floor_interval
    assert floor(1.0) == 2.0  # never denser than one look per two seconds
    assert floor(60.0, "slides") == pytest.approx(60.0 / 8)
    assert floor(3600.0, "slides") == PROFILES["slides"].floor_interval
    audio = choose_profile(make_info(has_video=False, is_audio_only=True), sig(), "auto",
                           "medium", None, 19.0)
    assert audio.params.floor_interval == 0.0


def test_every_named_profile_exists_with_sane_params() -> None:
    for name in ("slides", "screen", "talking_head", "broadcast", "fast_cut", "general",
                 "silent", "music_only", "audio_only"):
        assert name in PROFILES
    assert all(p.frame_width >= 0 for p in PROFILES.values())
    assert PROFILES["audio_only"].max_frames == 0


def _signals(make_video: MakeVideo, settings: Settings, name: str) -> tuple[Signals, float]:
    info = probe_file(make_video(name), settings)
    win = Window(None, None).resolve(info.duration)
    return measure_signals(make_video(name), info, win, settings), info.duration


def _auto(make_video: MakeVideo, settings: Settings, name: str) -> str:
    info = probe_file(make_video(name), settings)
    signals, duration = _signals(make_video, settings, name)
    return choose_profile(info, signals, "auto", "medium", None, duration).name


def test_slides_static_classified_slides(make_video: MakeVideo, settings: Settings) -> None:
    assert _auto(make_video, settings, "slides_static") == "slides"


def test_screen_recording_classified_screen(make_video: MakeVideo, settings: Settings) -> None:
    assert _auto(make_video, settings, "screen_recording") == "screen"


def test_fast_cut_classified_fast_cut(make_video: MakeVideo, settings: Settings) -> None:
    assert _auto(make_video, settings, "fast_cut") == "fast_cut"


def test_talking_head_classified_talking_head(make_video: MakeVideo, settings: Settings) -> None:
    assert _auto(make_video, settings, "talking_head_speech") == "talking_head"


def test_silence_ratio_none_without_audio_and_high_for_silent_track(make_video: MakeVideo,
                                                                    settings: Settings) -> None:
    assert _signals(make_video, settings, "silent_no_audio_stream")[0].silence_ratio is None
    assert _signals(make_video, settings, "silent_track")[0].silence_ratio >= 0.95  # type: ignore[operator]
    speaking = _signals(make_video, settings, "talking_head_speech")[0].silence_ratio
    assert speaking is not None and speaking < 0.5


def test_silent_corpus_videos_are_marked_silent(make_video: MakeVideo, settings: Settings) -> None:
    for name in ("silent_no_audio_stream", "silent_track"):
        info = probe_file(make_video(name), settings)
        signals, duration = _signals(make_video, settings, name)
        profile = choose_profile(info, signals, "auto", "medium", None, duration)
        assert "silent" in profile.reason.lower(), (name, profile)


def test_measure_signals_handles_a_long_video_with_bursts(make_video: MakeVideo,
                                                          settings: Settings) -> None:
    signals, _d = _signals(make_video, settings, "uhd_4k")
    assert 0.0 <= signals.static_ratio <= 1.0
