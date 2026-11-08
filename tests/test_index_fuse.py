"""Rank fusion and question routing."""
from __future__ import annotations

import pytest

from video_lens.errors import InvalidArgument
from video_lens.index.fuse import Route, fuse, route
from video_lens.index.models import Moment, TextUnit


def _v(t: float, score: float = 0.5, option: int | None = None) -> Moment:
    return Moment(t, score, ("visual",), option)


def _u(t: float, kind: str = "ocr", text: str = "x") -> TextUnit:
    return TextUnit(t, t + 2.0, kind, text)


def test_route_speech_needs_transcript() -> None:
    assert route("What does the narrator say about the budget?", True) == Route("speech", 2)
    assert route("What does the narrator say about the budget?", False) == Route("visual", 6)


def test_route_temporal_keywords() -> None:
    assert route("What happens after the explosion?", True) == Route("temporal", 6)
    assert route("In what order are the ingredients added?", False).kind == "temporal"
    assert route("How many times does the ball bounce?", False).kind == "temporal"


def test_route_default_visual() -> None:
    assert route("What color is the car?", True) == Route("visual", 6)


def test_route_budget_scales_images() -> None:
    assert route("What color is the car?", False, "low").images == 3
    assert route("What color is the car?", False, "high").images == 10
    assert route("What does the speaker say?", True, "low").images == 2


def test_route_rejects_unknown_budget() -> None:
    with pytest.raises(InvalidArgument):
        route("q", False, "huge")


def test_fuse_rewards_agreement() -> None:
    visual = [_v(10), _v(50)]
    ocr = [(_u(50), 3.0), (_u(90), 1.0)]
    fused = fuse(visual, {"ocr": ocr}, merge_gap=5.0, k=3)
    assert fused[0].t == 50.0
    assert set(fused[0].sources) == {"visual", "ocr"}


def test_fuse_merges_close_moments_and_unions_sources() -> None:
    fused = fuse([_v(10)], {"speech": [(_u(11, "speech"), 2.0)]}, merge_gap=5.0, k=3)
    assert len(fused) == 1
    assert fused[0].sources == ("visual", "speech")


def test_fuse_visual_only_when_no_text() -> None:
    fused = fuse([_v(5), _v(30)], {}, merge_gap=2.0, k=5)
    assert [m.t for m in fused] == [5.0, 30.0]


def test_fuse_text_only_when_no_visual() -> None:
    fused = fuse([], {"caption": [(_u(20, "caption"), 1.0)]}, merge_gap=2.0, k=5)
    assert len(fused) == 1 and fused[0].sources == ("caption",)


def test_fuse_keeps_option_from_visual() -> None:
    fused = fuse([_v(10, option=2)], {"ocr": [(_u(10), 1.0)]}, merge_gap=3.0, k=3)
    assert fused[0].option == 2


def test_fuse_top_k() -> None:
    fused = fuse([_v(float(t) * 20) for t in range(8)], {}, merge_gap=1.0, k=3)
    assert len(fused) == 3
