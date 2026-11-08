"""Tests for the Video-MME metadata loader."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from benchmarks.vmme.data import DataError, load_metadata


def _row(video_id: str, qn: int, answer: str = "A", duration: str = "medium") -> dict[str, Any]:
    return {
        "video_id": video_id, "duration": duration, "domain": "Knowledge",
        "sub_category": "Humanity & History",
        "url": f"https://www.youtube.com/watch?v=yt{video_id}", "videoID": f"yt{video_id}",
        "question_id": f"{video_id}-{qn}", "task_type": "Counting Problem",
        "question": f"Question {qn}?", "options": ["A. one", "B. two", "C. three", "D. four"],
        "answer": answer,
    }


def _write(tmp_path: Path, rows: list[dict[str, Any]]) -> Path:
    path = tmp_path / "test.parquet"
    pd.DataFrame(rows).to_parquet(path)
    return path


def test_load_metadata_groups_three_questions_per_video(tmp_path: Path) -> None:
    rows = [_row(v, q) for v in ("002", "001") for q in (1, 2, 3)]
    videos = load_metadata(tmp_path, parquet=_write(tmp_path, rows))
    assert [v.video_key for v in videos] == ["001", "002"]
    first = videos[0]
    assert first.youtube_id == "yt001"
    assert (first.duration_class, first.domain) == ("medium", "Knowledge")
    assert [q.question_id for q in first.questions] == ["001-1", "001-2", "001-3"]
    assert first.questions[0].options == ("A. one", "B. two", "C. three", "D. four")
    assert first.questions[0].video_key == "001"


def test_answer_must_be_one_of_the_option_letters(tmp_path: Path) -> None:
    rows = [_row("001", q, answer="E" if q == 1 else "A") for q in (1, 2, 3)]
    with pytest.raises(DataError, match="answer"):
        load_metadata(tmp_path, parquet=_write(tmp_path, rows))


def test_a_video_without_exactly_three_questions_raises(tmp_path: Path) -> None:
    with pytest.raises(DataError, match="3 questions"):
        load_metadata(tmp_path, parquet=_write(tmp_path, [_row("001", 1), _row("001", 2)]))


def test_missing_column_raises_data_error(tmp_path: Path) -> None:
    rows = [{k: v for k, v in _row("001", q).items() if k != "task_type"} for q in (1, 2, 3)]
    with pytest.raises(DataError, match="task_type"):
        load_metadata(tmp_path, parquet=_write(tmp_path, rows))


def test_models_are_frozen(tmp_path: Path) -> None:
    parquet = _write(tmp_path, [_row("001", q) for q in (1, 2, 3)])
    video = load_metadata(tmp_path, parquet=parquet)[0]
    with pytest.raises(AttributeError):
        video.domain = "x"  # type: ignore[misc]


@pytest.mark.network
def test_real_metadata_has_the_published_shape(tmp_path: Path) -> None:
    videos = load_metadata(tmp_path)
    assert len(videos) == 900
    assert sum(len(v.questions) for v in videos) == 2700
    per_class = {c: sum(v.duration_class == c for v in videos) for c in ("short", "medium", "long")}
    assert per_class == {"short": 300, "medium": 300, "long": 300}
