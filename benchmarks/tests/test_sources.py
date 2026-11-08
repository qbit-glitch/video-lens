"""Tests for the MMVU and MVBench loaders (no network: JSON and zips are injected)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from benchmarks.vmme.data import VideoMeta
from benchmarks.vmme.scoring import build_prompt
from benchmarks.vmme.sources import (
    MVBENCH_BASE,
    MVBENCH_TASKS,
    MVBENCH_ZIPS,
    download_direct,
    load_mmvu,
    load_mvbench,
    sample_stratified,
)


def mmvu_rows() -> list[dict[str, Any]]:
    mc = {"A": "10", "B": "5", "C": "12", "D": "15", "E": "20"}
    return [
        {"id": "validation_0", "video": "https://h/0.mp4", "question_type": "open-ended",
         "metadata": {"subject": "Art"}, "question": "Open?", "answer": "x"},
        {"id": "validation_1", "video": "https://h/1.mp4", "question_type": "multiple-choice",
         "metadata": {"subject": "Chemistry"}, "question": "How many grams?", "choices": mc,
         "answer": "A"},
        {"id": "validation_2", "video": "https://h/2.mp4", "question_type": "multiple-choice",
         "metadata": {"subject": "Art"}, "question": "Broken?", "choices": {"A": "x", "C": "y"},
         "answer": "A"},
    ]


def test_mmvu_keeps_only_valid_multiple_choice_questions() -> None:
    loaded = load_mmvu(lambda url: mmvu_rows())
    assert [v.video_key for v in loaded.videos] == ["mmvu_1"]
    assert loaded.excluded == {"mmvu_0": "open-ended question (not scored here)",
                               "mmvu_2": "no multiple-choice question with a unique correct option"}
    video = loaded.videos[0]
    assert video.url == "https://h/1.mp4" and video.domain == "Chemistry"
    q = video.questions[0]
    assert q.question_id == "mmvu_1-1" and q.answer == "A" and len(q.options) == 5
    assert q.options[4] == "E. 20"
    assert "(A, B, C, D, or E)" in build_prompt(q)


def test_mmvu_prompt_never_mentions_the_dataset_or_the_video_url() -> None:
    q = load_mmvu(lambda url: mmvu_rows()).videos[0].questions[0]
    prompt = build_prompt(q)
    assert "mmvu" not in prompt.lower() and "http" not in prompt


class FakeZip:
    def __init__(self, names: list[str]) -> None:
        self.names = names

    def __enter__(self) -> FakeZip:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def namelist(self) -> list[str]:
        return self.names


def mvbench_json(url: str) -> list[dict[str, Any]]:
    task = url.rsplit("/", 1)[-1].removesuffix(".json")
    if task == "action_antonym":
        return [
            {"video": "166583.webm", "question": "What is the action?",
             "candidates": ["Not sure", "Scattering something down", "Piling something up"],
             "answer": "Piling something up"},
            {"video": "missing.webm", "question": "Q?", "candidates": ["a", "b"], "answer": "a"},
            {"video": "166583.webm", "question": "Q?", "candidates": ["a", "a"], "answer": "a"},
        ]
    if task == "fine_grained_action":
        return [{"video": "validation/bathing/g_1.mp4", "question": "What?",
                 "candidates": ["bathing", "boiling"], "answer": "bathing"}]
    if task == "action_count":
        return [{"video": "dup.mp4", "question": "How many?", "candidates": ["1", "2"],
                 "answer": "2"}]
    return []


def mvbench_opener(url: str) -> FakeZip:
    if url.endswith("ssv2_video.zip"):
        return FakeZip(["ssv2_video/", "ssv2_video/166583.webm"])
    if url.endswith("Moments_in_Time_Raw.zip"):
        return FakeZip(["Moments_in_Time_Raw/validation/bathing/g_1.mp4",
                        "Moments_in_Time_Raw/validation/boiling/g_1.mp4"])
    if url.endswith("perception.zip"):
        return FakeZip(["videos/dup.mp4"])
    if url.endswith("star.zip"):
        return FakeZip(["Charades_v1_480/dup.mp4"])
    return FakeZip([])


def test_mvbench_matches_questions_to_zip_members_and_names_every_exclusion() -> None:
    loaded = load_mvbench(mvbench_json, mvbench_opener)
    assert [v.video_key for v in loaded.videos] == [
        "mvb_action_antonym_000", "mvb_fine_grained_action_000"]
    sub = loaded.index["mvb_fine_grained_action_000"]
    assert sub.name == "Moments_in_Time_Raw/validation/bathing/g_1.mp4"
    assert loaded.excluded["mvb_action_antonym_001"] == "video not found in the official zips"
    assert loaded.excluded["mvb_action_antonym_002"] == \
        "no multiple-choice question with a unique correct option"
    assert loaded.excluded["mvb_action_count_000"] == "video name is ambiguous across zips"
    entry = loaded.index["mvb_action_antonym_000"]
    assert entry.chunk == f"{MVBENCH_BASE}/video/ssv2_video.zip"
    assert entry.name == "ssv2_video/166583.webm"
    q = loaded.videos[0].questions[0]
    assert q.answer == "C" and q.options[2] == "C. Piling something up"
    assert "(A, B, or C)" in build_prompt(q)


def test_mvbench_covers_twenty_tasks_in_eleven_zips() -> None:
    assert len(MVBENCH_TASKS) == 20 and len(set(MVBENCH_TASKS)) == 20
    assert len(MVBENCH_ZIPS) == 11


def video(key: str, group: str) -> VideoMeta:
    return VideoMeta(key, key, "u", group, "t", "n/a", ())


def test_stratified_sample_spreads_over_groups_and_is_reproducible() -> None:
    vids = [video(f"a{i}", "A") for i in range(10)] + [video(f"b{i}", "B") for i in range(10)]
    first = sample_stratified(vids, lambda v: v.domain, 6, seed=1)
    again = sample_stratified(vids, lambda v: v.domain, 6, seed=1)
    assert first == again
    assert sum(v.domain == "A" for v in first) == 3
    assert sample_stratified(vids, lambda v: v.domain, 99, seed=1) == sorted(
        vids, key=lambda v: v.video_key)


class FakeResponse:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def read(self, n: int = -1) -> bytes:
        chunk = self.data[self.pos:] if n < 0 else self.data[self.pos:self.pos + n]
        self.pos += len(chunk)
        return chunk


def test_download_direct_writes_the_file_and_leaves_no_part_file(tmp_path: Path) -> None:
    dest = tmp_path / "videos" / "v.mp4"
    out = download_direct("https://h/v.mp4", dest, opener=lambda u: FakeResponse(b"abc" * 5))
    assert out == dest and dest.read_bytes() == b"abc" * 5
    assert not list(dest.parent.glob("*.part"))


def test_download_direct_failure_leaves_nothing_behind(tmp_path: Path) -> None:
    def boom(url: str) -> FakeResponse:
        raise OSError("network down")

    dest = tmp_path / "v.mp4"
    with pytest.raises(OSError, match="network down"):
        download_direct("https://h/v.mp4", dest, opener=boom)
    assert not dest.exists() and not list(tmp_path.glob("*.part"))
