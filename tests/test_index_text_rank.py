"""BM25 retrieval over speech, OCR and caption text."""
from __future__ import annotations

from factories import make_record
from video_lens.index.models import TextUnit
from video_lens.index.text_rank import rank_units, speech_units
from video_lens.models import Segment, Transcript
from video_lens.timeline import normalize_text, search


def _u(t: float, text: str, kind: str = "ocr") -> TextUnit:
    return TextUnit(t, t + 1.0, kind, text)


def test_exact_term_ranks_first() -> None:
    units = [_u(1, "revenue chart"), _u(2, "the quarterly report"), _u(3, "report report intro")]
    hits = rank_units(units, "report", 5)
    assert [u.t for u, _ in hits][0] == 3.0
    assert {u.t for u, _ in hits} == {2.0, 3.0}


def test_prefix_match_for_long_tokens() -> None:
    hits = rank_units([_u(1, "Presentation outline")], "present", 3)
    assert len(hits) == 1
    assert rank_units([_u(1, "cat")], "ca", 3) == []  # prefixes need 3+ characters


def test_accents_and_case_ignored() -> None:
    assert len(rank_units([_u(1, "Café MENU")], "cafe menu", 3)) == 1


def test_rare_term_outranks_common_term() -> None:
    units = [_u(1, "the the the"), _u(2, "the zebra"), _u(3, "the the cat")]
    hits = rank_units(units, "the zebra", 3)
    assert hits[0][0].t == 2.0


def test_no_match_returns_empty() -> None:
    assert rank_units([_u(1, "hello")], "zzz", 3) == []
    assert rank_units([], "hello", 3) == []
    assert rank_units([_u(1, "hello")], "   ", 3) == []


def test_cjk_substring_match() -> None:
    hits = rank_units([_u(1, "这是视频内容"), _u(2, "完全无关")], "视频", 3)
    assert [u.t for u, _ in hits] == [1.0]


def test_ties_break_by_time_and_k_limits() -> None:
    units = [_u(5, "alpha"), _u(1, "alpha"), _u(3, "alpha")]
    assert [u.t for u, _ in rank_units(units, "alpha", 2)] == [1.0, 3.0]


def test_speech_units_from_record() -> None:
    rec = make_record(transcript=Transcript("en", "x", "present", (
        Segment(0.0, 2.0, "hello there"), Segment(2.0, 4.0, "bye"))))
    units = speech_units(rec)
    assert [(u.t, u.end, u.kind, u.text) for u in units] == [
        (0.0, 2.0, "speech", "hello there"), (2.0, 4.0, "speech", "bye")]


def test_existing_timeline_search_unchanged() -> None:
    rec = make_record(transcript=Transcript("en", "x", "present", (
        Segment(0.0, 2.0, "Hello wörld"), Segment(2.0, 4.0, "second line"))))
    hits = search(rec, "world", 5)
    assert len(hits) == 1 and hits[0].start == 0.0
    assert normalize_text("Hello Wörld!") == "hello world"


def test_stopword_only_question_matches_nothing() -> None:
    units = [_u(1, "the cat is at the door"), _u(2, "what is the plan")]
    assert rank_units(units, "What is the?", 5) == []


def test_question_without_content_overlap_returns_nothing() -> None:
    garden = [_u(1, "plant the tomatoes at the edge", "speech"),
              _u(2, "water the roses of the garden", "speech")]
    assert rank_units(garden, "What colour is the car at the end of the video?", 5) == []


def test_relative_cutoff_drops_weak_hits() -> None:
    units = [_u(1, "zebra zebra crossing"), _u(2, "zebra"), _u(3, "a long note " * 20 + "zebra")]
    kept = [u.t for u, _ in rank_units(units, "zebra crossing", 5)]
    assert kept[0] == 1.0 and 3.0 not in kept
