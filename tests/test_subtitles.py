"""Tests for subtitle parsing, rolling-caption cleanup, clipping, and selection."""
from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from video_lens.config import Settings
from video_lens.models import Segment
from video_lens.probe import probe_file
from video_lens.transcribe.subtitles import (
    clip,
    collapse_rolling,
    extract_embedded,
    parse_subtitles,
    pick_subtitle,
    rank_subtitles,
)

SRT = """1
00:00:01,000 --> 00:00:02,500
Hello world

2
00:00:03,000 --> 00:00:04,000
Second & last
"""

VTT = """WEBVTT
Kind: captions
Language: en

NOTE this is a comment
spanning two lines

STYLE
::cue { color: red }

00:00:01.000 --> 00:00:02.500 align:start position:0%
<c.colorE5E5E5>Hello</c> <00:00:01.500><c>world</c>

2
00:00:03.000 --> 00:00:04.000
Second &amp; last
"""

# The shape of YouTube auto-captions: each cue repeats the previous line, plus tiny 10 ms cues.
ROLLING = """WEBVTT

00:00:00.000 --> 00:00:02.000
hello everyone

00:00:02.000 --> 00:00:02.010
hello everyone

00:00:02.010 --> 00:00:04.000
hello everyone
welcome to the show

00:00:04.000 --> 00:00:04.010
welcome to the show

00:00:04.010 --> 00:00:06.000
welcome to the show
let us begin
"""

MakeVideo = Callable[[str], Path]


def _write(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_srt_and_vtt_parse_to_same_segments(tmp_path: Path) -> None:
    expected = [Segment(1.0, 2.5, "Hello world"), Segment(3.0, 4.0, "Second & last")]
    assert parse_subtitles(_write(tmp_path, "a.srt", SRT)) == expected
    assert parse_subtitles(_write(tmp_path, "a.vtt", VTT)) == expected


def test_vtt_header_and_notes_do_not_leak(tmp_path: Path) -> None:
    text = " ".join(s.text for s in parse_subtitles(_write(tmp_path, "a.vtt", VTT)))
    for leaked in ("WEBVTT", "Kind", "Language", "NOTE", "STYLE", "color", "comment"):
        assert leaked not in text


def test_inline_tags_and_html_entities_removed(tmp_path: Path) -> None:
    srt = "1\n00:00:00,000 --> 00:00:01,000\n<i>Tom &amp; Jerry</i>&nbsp;{\\an8}rock\n"
    assert parse_subtitles(_write(tmp_path, "t.srt", srt))[0].text == "Tom & Jerry rock"


def test_vtt_short_timestamps_without_hours(tmp_path: Path) -> None:
    vtt = "WEBVTT\n\n01:05.500 --> 01:07.000\nShort form\n"
    seg = parse_subtitles(_write(tmp_path, "s.vtt", vtt))[0]
    assert (seg.start, seg.end, seg.text) == (65.5, 67.0, "Short form")


def test_json3_parses(tmp_path: Path) -> None:
    data = {"events": [
        {"tStartMs": 1000, "dDurationMs": 1500, "segs": [{"utf8": "Hello "}, {"utf8": "world"}]},
        {"tStartMs": 3000, "dDurationMs": 1000, "segs": [{"utf8": "Bye"}]},
        {"tStartMs": 5000},
    ]}
    segs = parse_subtitles(_write(tmp_path, "c.json3", json.dumps(data)))
    assert segs == [Segment(1.0, 2.5, "Hello world"), Segment(3.0, 4.0, "Bye")]


def test_ttml_parses_clock_times(tmp_path: Path) -> None:
    ttml = ('<tt><body><div><p begin="00:00:01.000" end="00:00:02.000">Hi <span>there</span></p>'
            "</div></body></tt>")
    assert parse_subtitles(_write(tmp_path, "c.ttml", ttml)) == [Segment(1.0, 2.0, "Hi there")]


def test_empty_or_garbage_file_returns_empty_list(tmp_path: Path) -> None:
    assert parse_subtitles(_write(tmp_path, "e.srt", "")) == []
    garbage = tmp_path / "g.vtt"
    garbage.write_bytes(b"\x00\xff\xfe garbage \x00")
    assert parse_subtitles(garbage) == []
    assert parse_subtitles(tmp_path / "missing.srt") == []
    assert parse_subtitles(_write(tmp_path, "bad.json3", "{not json")) == []


def test_rolling_auto_captions_collapse_to_unique_phrases(tmp_path: Path) -> None:
    raw = parse_subtitles(_write(tmp_path, "r.vtt", ROLLING))
    assert len(raw) == 5
    clean = collapse_rolling(raw)
    assert [s.text for s in clean] == ["hello everyone", "welcome to the show", "let us begin"]
    assert [s.start for s in clean] == sorted(s.start for s in clean)
    assert clean[0].start == 0.0 and clean[-1].end == 6.0
    assert all(a.end <= b.start + 1e-6 for a, b in zip(clean, clean[1:], strict=False))


def test_collapse_leaves_normal_captions_alone() -> None:
    normal = [Segment(0, 2, "one"), Segment(2, 4, "two"), Segment(4, 6, "one")]
    assert collapse_rolling(normal) == normal


def test_clip_includes_overlapping_cues_only() -> None:
    segs = [Segment(0, 2, "a"), Segment(2, 4, "b"), Segment(4, 6, "c")]
    assert [s.text for s in clip(segs, 2.5, 3.5)] == ["b"]
    assert [s.text for s in clip(segs, 1.0, 5.0)] == ["a", "b", "c"]
    assert clip(segs, 2.0, 4.0) == [segs[1]]
    assert clip(segs, 10.0, 20.0) == []


def test_pick_subtitle_prefers_manual_then_language_order(tmp_path: Path) -> None:
    p = {k: tmp_path / f"{i}.vtt" for i, k in enumerate(
        ["auto:en", "manual:fr", "manual:en", "auto:de-orig"])}
    assert pick_subtitle(p, ["en"]) == ("manual:en", p["manual:en"])
    assert pick_subtitle(p, ["fr", "en"]) == ("manual:fr", p["manual:fr"])
    # a requested language beats a better-quality track in another language:
    assert pick_subtitle(p, ["de"]) == ("auto:de-orig", p["auto:de-orig"])
    assert pick_subtitle(p, ["ja"]) == ("manual:en", p["manual:en"])  # no match: first manual
    assert pick_subtitle(p, []) == ("manual:en", p["manual:en"])
    assert pick_subtitle({"auto:en-US": tmp_path / "x.vtt"}, ["en"])[0] == "auto:en-US"  # type: ignore[index]
    assert pick_subtitle({"auto:de-orig": tmp_path / "y.vtt"}, ["de"])[0] == "auto:de-orig"  # type: ignore[index]
    assert pick_subtitle({}, ["en"]) is None


def test_extract_embedded_from_corpus_mkv(make_video: MakeVideo, settings: Settings,
                                          tmp_path: Path) -> None:
    video = make_video("embedded_subs")
    assert probe_file(video, settings).embedded_subtitle_langs == ("eng",)
    out = extract_embedded(video, 0, tmp_path / "emb.srt", settings)
    assert out is not None
    texts = [s.text for s in parse_subtitles(out)]
    assert texts == ["Hello from the subtitle track.", "Second line of embedded text."]


def test_extract_embedded_missing_stream_returns_none(make_video: MakeVideo, settings: Settings,
                                                      tmp_path: Path) -> None:
    assert extract_embedded(make_video("embedded_subs"), 5, tmp_path / "x.srt", settings) is None
    assert extract_embedded(make_video("tiny_1s"), 0, tmp_path / "y.srt", settings) is None


def test_rank_subtitles_orders_every_candidate_best_first(tmp_path: Path) -> None:
    files = {k: tmp_path / f"{i}.vtt" for i, k in enumerate(
        ["auto:en", "manual:fr", "manual:en", "auto:de-orig"])}
    ranked = [key for key, _path in rank_subtitles(files, ["de", "en"])]
    assert ranked == ["auto:de-orig", "manual:en", "auto:en", "manual:fr"]
    assert rank_subtitles(files, [])[0][0] == "manual:en"
    assert rank_subtitles({}, ["en"]) == []
    first = pick_subtitle(files, ["fr"])
    assert first is not None and first[0] == rank_subtitles(files, ["fr"])[0][0]


def test_marker_only_cues_are_dropped_but_lyrics_and_speech_stay(tmp_path: Path) -> None:
    def cue(n: int, text: str) -> str:
        return f"{n}\n00:00:{n:02d},000 --> 00:00:{n:02d},900\n{text}\n\n"

    srt = "".join(cue(i, t) for i, t in enumerate(
        ["[Music]", "♪♪", "(applause)", "[Applause] ", "♪ ♫ ♪", "♪ la la la ♪", "Hello world",
         "[Music] and then he spoke"], start=1))
    kept = [s.text for s in parse_subtitles(_write(tmp_path, "m.srt", srt))]
    assert kept == ["♪ la la la ♪", "Hello world", "[Music] and then he spoke"]
