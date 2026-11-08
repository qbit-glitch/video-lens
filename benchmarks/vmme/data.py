"""Video-MME metadata: questions grouped by video.

Dataset: ``lmms-eval/Video-MME`` on Hugging Face (renamed from ``lmms-lab/Video-MME``).
"""
from __future__ import annotations

import logging
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

__all__ = ["PARQUET_URL", "DataError", "Question", "VideoMeta", "load_metadata"]

logger = logging.getLogger(__name__)

PARQUET_URL = ("https://huggingface.co/datasets/lmms-eval/Video-MME/resolve/main/"
               "videomme/test-00000-of-00001.parquet")
_COLUMNS = ("video_id", "duration", "domain", "sub_category", "url", "videoID", "question_id",
            "task_type", "question", "options", "answer")
_QUESTIONS_PER_VIDEO = 3
_LETTERS = "ABCD"


class DataError(ValueError):
    """The metadata does not have the expected shape."""


@dataclass(frozen=True)
class Question:
    """One multiple-choice question about one video."""

    question_id: str
    video_key: str
    youtube_id: str
    task_type: str
    question: str
    options: tuple[str, ...]
    answer: str


@dataclass(frozen=True)
class VideoMeta:
    """A video and its questions."""

    video_key: str
    youtube_id: str
    url: str
    domain: str
    sub_category: str
    duration_class: str
    questions: tuple[Question, ...]


def _download(dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(".part")
    logger.info("downloading Video-MME metadata to %s", dest)
    with urllib.request.urlopen(PARQUET_URL, timeout=60) as resp, part.open("wb") as out:  # noqa: S310
        out.write(resp.read())
    part.replace(dest)
    return dest


def _question(row: Any) -> Question:
    options = tuple(str(o) for o in row["options"])
    answer = str(row["answer"]).strip()
    valid = _LETTERS[: len(options)]
    if len(answer) != 1 or answer not in valid:
        raise DataError(f"question {row['question_id']}: answer {answer!r} is not one of {valid}")
    return Question(
        question_id=str(row["question_id"]), video_key=str(row["video_id"]),
        youtube_id=str(row["videoID"]), task_type=str(row["task_type"]),
        question=str(row["question"]), options=options, answer=answer,
    )


def load_metadata(cache_dir: Path, parquet: Path | None = None) -> list[VideoMeta]:
    """All videos with their questions, sorted by ``video_key``.

    Downloads the parquet into ``cache_dir`` when ``parquet`` is not given and no copy exists.
    """
    path = parquet or cache_dir / "videomme-test.parquet"
    if not path.exists():
        _download(path)
    frame = pd.read_parquet(path)
    missing = [c for c in _COLUMNS if c not in frame.columns]
    if missing:
        raise DataError(f"metadata is missing columns: {', '.join(missing)}")
    groups: dict[str, list[Any]] = defaultdict(list)
    for _, row in frame.iterrows():
        groups[str(row["video_id"])].append(row)
    videos: list[VideoMeta] = []
    for key in sorted(groups):
        rows = groups[key]
        if len(rows) != _QUESTIONS_PER_VIDEO:
            raise DataError(f"video {key} has {len(rows)} questions, expected "
                            f"{_QUESTIONS_PER_VIDEO} (3 questions per video)")
        first = rows[0]
        videos.append(VideoMeta(
            video_key=key, youtube_id=str(first["videoID"]), url=str(first["url"]),
            domain=str(first["domain"]), sub_category=str(first["sub_category"]),
            duration_class=str(first["duration"]),
            questions=tuple(sorted((_question(r) for r in rows), key=lambda q: q.question_id)),
        ))
    return videos
