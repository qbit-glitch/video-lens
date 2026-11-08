"""Query-aware frame ranking: option queries, cosine scores, temporal NMS."""
from __future__ import annotations

import numpy as np

from index_fakes import PALETTE, FakeEmbedder
from video_lens.index.models import EmbedLayer
from video_lens.index.retrieve import default_gap, option_queries, rank_frames, search_visual


def _layer(colors: list[str], interval: float = 1.0) -> EmbedLayer:
    """One frame per second; each second shows the given color."""
    frames = np.zeros((len(colors), 224, 224, 3), dtype=np.uint8)
    for i, name in enumerate(colors):
        frames[i] = PALETTE[name]
    times = np.arange(len(colors), dtype=np.float32) * interval
    vectors = FakeEmbedder().embed_images(frames).astype(np.float16)
    return EmbedLayer("fake", interval, times, vectors)


SEGMENTS = ["red"] * 2 + ["green"] * 2 + ["blue"] * 2


def test_top_hit_is_matching_color_moment() -> None:
    hits = search_visual(_layer(SEGMENTS), FakeEmbedder(), "blue", (), 3, 1.0)
    assert 4.0 <= hits[0].t < 6.0
    assert hits[0].sources == ("visual",) and hits[0].option is None


def test_nms_enforces_min_gap() -> None:
    hits = search_visual(_layer(SEGMENTS * 2), FakeEmbedder(), "red", (), 6, 3.0)
    times = sorted(h.t for h in hits)
    assert all(b - a >= 3.0 for a, b in zip(times, times[1:], strict=False))


def test_window_restricts_results() -> None:
    hits = search_visual(_layer(SEGMENTS), FakeEmbedder(), "red", (), 5, 0.5, window=(3.0, 6.0))
    assert hits and all(3.0 <= h.t <= 6.0 for h in hits)


def test_option_scoring_records_best_option() -> None:
    hits = search_visual(_layer(SEGMENTS), FakeEmbedder(), "what color", ("red", "green"), 4, 1.0)
    green = next(h for h in hits if 2.0 <= h.t < 4.0)
    red = next(h for h in hits if h.t < 2.0)
    assert green.option == 1 and red.option == 0


def test_long_question_keeps_option_text() -> None:
    [query] = option_queries("why " * 200, ["zebra"], max_chars=220)
    assert query.endswith("zebra") and len(query) <= 220


def test_no_options_gives_the_question_alone() -> None:
    assert option_queries("find the cat", []) == ["find the cat"]


def test_eleven_options_allowed() -> None:
    hits = search_visual(_layer(SEGMENTS), FakeEmbedder(), "q", tuple("red" for _ in range(11)),
                         3, 1.0)
    assert hits


def test_k_larger_than_frames_returns_all_nms_survivors() -> None:
    layer = _layer(["red", "blue"])
    hits = rank_frames(layer, FakeEmbedder().embed_texts(["red"]), 10, 0.5)
    assert len(hits) == 2


def test_empty_layer_returns_empty() -> None:
    empty = EmbedLayer("fake", 1.0, np.zeros(0, np.float32), np.zeros((0, 8), np.float16))
    assert rank_frames(empty, FakeEmbedder().embed_texts(["red"]), 3, 1.0) == []


def test_default_gap_scales() -> None:
    assert default_gap(600.0, 6, 0.5) == 50.0
    assert default_gap(10.0, 6, 2.0) == 4.0
