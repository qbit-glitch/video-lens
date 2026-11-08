"""Tests for the sourced published-results registry."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from benchmarks.vmme.published import PublishedResult, UnsourcedResult, load_published


def entry(**kw: Any) -> dict[str, Any]:
    base: dict[str, Any] = dict(
        model="ExampleVLM-7B", paper="An Example Paper", venue="ICLR", year=2025, split="medium",
        setting="no_subtitles", accuracy=64.3, source_url="https://arxiv.org/abs/2400.00000",
        quote="ExampleVLM-7B reaches 64.3 on the medium split without subtitles.",
        retrieved_on="2026-11-08", notes="", locator="Table 3, Video-MME medium, w/o subs")
    base.update(kw)
    return base


def write(tmp_path: Path, rows: list[dict[str, Any]]) -> Path:
    path = tmp_path / "published.json"
    path.write_text(json.dumps(rows))
    return path


def test_valid_published_entry_loads(tmp_path: Path) -> None:
    (row,) = load_published(write(tmp_path, [entry()]))
    assert row == PublishedResult(**entry())
    assert load_published(write(tmp_path, [])) == []


@pytest.mark.parametrize("change", [
    {"source_url": ""}, {"source_url": "http://example.com/paper"},
    {"source_url": "ftp://x"}, {"quote": ""}, {"quote": "   "}, {"retrieved_on": ""},
    {"retrieved_on": "yesterday"}, {"retrieved_on": "2026-13-45"},
    {"split": "tiny"}, {"setting": "audio"}, {"accuracy": -1.0}, {"accuracy": 101.0},
    {"model": ""}, {"paper": ""}, {"locator": ""}, {"locator": "  "},
])
def test_published_rejects_missing_https_quote_or_date(
    tmp_path: Path, change: dict[str, Any]
) -> None:
    with pytest.raises(UnsourcedResult):
        load_published(write(tmp_path, [entry(**change)]))


def test_published_rejects_a_quote_that_does_not_contain_the_number() -> None:
    with pytest.raises(UnsourcedResult, match="64.3"):
        PublishedResult(**entry(quote="ExampleVLM-7B performs strongly on the medium split."))


@pytest.mark.parametrize(("accuracy", "quote"), [
    (64.3, "| ExampleVLM | 64.3 | 70.1 |"), (71.0, "reaches 71.0%"), (71.0, "reaches 71 %"),
    (58.45, "a score of 58.45"),
])
def test_number_may_appear_as_written(accuracy: float, quote: str) -> None:
    assert PublishedResult(**entry(accuracy=accuracy, quote=quote)).accuracy == accuracy


def test_number_must_not_match_inside_another_number() -> None:
    with pytest.raises(UnsourcedResult):
        PublishedResult(**entry(accuracy=4.3, quote="it scores 64.35 overall"))


def test_malformed_files_are_rejected_with_a_clear_error(tmp_path: Path) -> None:
    path = tmp_path / "p.json"
    path.write_text("{not json")
    with pytest.raises(UnsourcedResult, match="JSON"):
        load_published(path)
    path.write_text(json.dumps({"not": "a list"}))
    with pytest.raises(UnsourcedResult, match="list"):
        load_published(path)
    with pytest.raises(UnsourcedResult, match="missing field"):
        load_published(write(tmp_path, [{k: v for k, v in entry().items() if k != "quote"}]))


def test_number_must_be_written_exactly_not_just_rounded_to_it() -> None:
    """64.36 may not be accepted on the strength of a source that says 64.4."""
    with pytest.raises(UnsourcedResult):
        PublishedResult(**entry(accuracy=64.36, quote="it reaches 64.4 on medium"))
    with pytest.raises(UnsourcedResult):
        PublishedResult(**entry(accuracy=64.4, quote="it reaches 64.36 on medium"))
    exact = PublishedResult(**entry(accuracy=64.4, quote="it reaches 64.4 on medium"))
    assert exact.accuracy == 64.4
