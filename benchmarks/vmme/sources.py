"""Other public video-QA datasets, turned into the harness's ``VideoMeta`` / ``Question`` shapes.

* MMVU (``yale-nlp/MMVU``): the validation split, multiple-choice questions only (the test
  answers are not public). Videos are plain mp4 files fetched over HTTP.
* MVBench (``OpenGVLab/MVBench``): 20 temporal tasks, 200 questions each. Videos are inside
  zips read with HTTP range requests. A task whose videos are not found in the zips (frame
  folders, files that are not hosted) is excluded and named, never silently dropped.

Every question is its own video entry (one question per video), with ids ``<video_key>-1``.
"""
from __future__ import annotations

import json
import logging
import random
import shutil
import urllib.request
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from benchmarks.vmme.acquire import Opener, ZipEntry, remote_zip_opener
from benchmarks.vmme.data import Question, VideoMeta
from benchmarks.vmme.scoring import option_letters

__all__ = ["DATASET_IDS", "MMVU_URL", "MVBENCH_BASE", "MVBENCH_TASKS", "MVBENCH_ZIPS", "Loaded",
           "download_direct", "load_mmvu", "load_mvbench", "sample_stratified"]

logger = logging.getLogger(__name__)

DATASET_IDS = {"videomme": "lmms-eval/Video-MME", "mmvu": "yale-nlp/MMVU",
               "mvbench": "OpenGVLab/MVBench"}
MMVU_URL = "https://huggingface.co/datasets/yale-nlp/MMVU/resolve/main/validation.json"
MVBENCH_BASE = "https://huggingface.co/datasets/OpenGVLab/MVBench/resolve/main"
MVBENCH_TASKS: tuple[str, ...] = (
    "action_antonym", "action_count", "action_localization", "action_prediction",
    "action_sequence", "character_order", "counterfactual_inference", "egocentric_navigation",
    "episodic_reasoning", "fine_grained_action", "fine_grained_pose", "moving_attribute",
    "moving_count", "moving_direction", "object_existence", "object_interaction",
    "object_shuffle", "scene_transition", "state_change", "unexpected_action")
MVBENCH_ZIPS: tuple[str, ...] = (
    "FunQA_test", "Moments_in_Time_Raw", "clevrer", "data0613", "perception", "scene_qa",
    "ssv2_video", "sta", "star", "tvqa", "vlnqa")
_NO_FIT = "no multiple-choice question with a unique correct option"


@dataclass(frozen=True)
class Loaded:
    """A dataset ready for selection: every candidate video, exclusions, and the fetch index."""

    dataset: str
    videos: tuple[VideoMeta, ...]
    excluded: Mapping[str, str]
    index: Mapping[str, ZipEntry]


def sample_stratified(videos: Sequence[VideoMeta], group_of: Callable[[VideoMeta], str],
                      total: int, seed: int) -> list[VideoMeta]:
    """``total`` videos spread evenly over the groups (seeded, reproducible)."""
    if total >= len(videos):
        return sorted(videos, key=lambda v: v.video_key)
    rng = random.Random(seed)  # noqa: S311  (reproducible sampling, not security)
    groups: dict[str, list[VideoMeta]] = defaultdict(list)
    for v in sorted(videos, key=lambda v: v.video_key):
        groups[group_of(v)].append(v)
    for members in groups.values():
        rng.shuffle(members)
    chosen: list[VideoMeta] = []
    names = sorted(groups)
    while len(chosen) < total and any(groups.values()):
        for name in names:
            if groups[name] and len(chosen) < total:
                chosen.append(groups[name].pop())
    return sorted(chosen, key=lambda v: v.video_key)


def _json(url: str) -> Any:
    with urllib.request.urlopen(url, timeout=120) as resp:  # noqa: S310
        return json.loads(resp.read())


def _format_options(texts: Sequence[str]) -> tuple[str, ...]:
    letters = option_letters(len(texts))
    return tuple(f"{letter}. {text}" for letter, text in zip(letters, texts, strict=True))


def _entry(key: str, ident: str, url: str, domain: str, task_type: str, question: str,
           options: Sequence[str], answer: str) -> VideoMeta:
    q = Question(f"{key}-1", key, ident, task_type, question, _format_options(options), answer)
    return VideoMeta(key, ident, url, domain, task_type, "n/a", (q,))


def load_mmvu(fetch_json: Callable[[str], Any] = _json) -> Loaded:
    """MMVU validation, multiple-choice questions (five options each)."""
    rows = fetch_json(MMVU_URL)
    videos: list[VideoMeta] = []
    excluded: dict[str, str] = {}
    for row in rows:
        key = "mmvu_" + str(row["id"]).rsplit("_", 1)[-1]
        if row.get("question_type") != "multiple-choice":
            excluded[key] = "open-ended question (not scored here)"
            continue
        choices = row.get("choices") or {}
        letters = sorted(choices)
        answer = str(row.get("answer", "")).strip()
        if letters != list(option_letters(len(letters))) or answer not in letters:
            excluded[key] = _NO_FIT
            continue
        subject = str((row.get("metadata") or {}).get("subject", "unknown"))
        videos.append(_entry(key, key, str(row["video"]), subject, "multiple-choice",
                             str(row["question"]), [str(choices[x]) for x in letters], answer))
    return Loaded("yale-nlp/MMVU", tuple(videos), excluded, {})


def _mvbench_item(task: str, idx: int, row: Mapping[str, Any]) -> VideoMeta | str:
    """One MVBench question as a VideoMeta, or the reason it cannot be used."""
    candidates = [str(c) for c in row.get("candidates", [])]
    answer_text = str(row.get("answer", ""))
    if candidates.count(answer_text) != 1 or not 2 <= len(candidates) <= 10:
        return _NO_FIT
    answer = option_letters(len(candidates))[candidates.index(answer_text)]
    key = f"mvb_{task}_{idx:03d}"
    return _entry(key, key, str(row["video"]), "MVBench", task, str(row["question"]),
                  candidates, answer)


def load_mvbench(fetch_json: Callable[[str], Any] = _json,
                 opener: Opener = remote_zip_opener) -> Loaded:
    """MVBench: every task's questions matched to a video inside the official zips."""
    members = _list_members([f"{MVBENCH_BASE}/video/{name}.zip" for name in MVBENCH_ZIPS], opener)
    videos: list[VideoMeta] = []
    excluded: dict[str, str] = {}
    fetch_index: dict[str, ZipEntry] = {}
    for task in MVBENCH_TASKS:
        for idx, row in enumerate(fetch_json(f"{MVBENCH_BASE}/json/{task}.json")):
            item = _mvbench_item(task, idx, row)
            key = f"mvb_{task}_{idx:03d}"
            if isinstance(item, str):
                excluded[key] = item
                continue
            wanted = str(row["video"])
            matches = [m for m in members.get(PurePosixPath(wanted).name, [])
                       if m.name == wanted or m.name.endswith("/" + wanted)]
            if len(matches) != 1:
                excluded[key] = ("video not found in the official zips" if not matches
                                 else "video name is ambiguous across zips")
                continue
            fetch_index[item.youtube_id] = matches[0]
            videos.append(item)
    return Loaded("OpenGVLab/MVBench", tuple(videos), excluded, fetch_index)


def _list_members(urls: Sequence[str], opener: Opener) -> dict[str, list[ZipEntry]]:
    """``file name -> every zip member with that name`` (names repeat across zips and folders)."""
    out: dict[str, list[ZipEntry]] = defaultdict(list)
    for url in urls:
        with opener(url) as archive:
            for name in archive.namelist():
                if not name.endswith("/"):
                    out[PurePosixPath(name).name].append(ZipEntry(url, name))
    return out


def download_direct(url: str, dest: Path, opener: Callable[[str], Any] | None = None) -> Path:
    """Download one file over HTTP to ``dest`` (written via a ``.part`` file)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    open_url = opener or (lambda u: urllib.request.urlopen(u, timeout=300))  # noqa: S310
    try:
        with open_url(url) as resp, part.open("wb") as out:
            shutil.copyfileobj(resp, out, 1024 * 1024)
        part.replace(dest)
    finally:
        part.unlink(missing_ok=True)
    return dest
