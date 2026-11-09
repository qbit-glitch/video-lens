"""On-disk state of a benchmark stage: paths, the selection file, and the freeze guard.

The freeze record pins everything that could change an outcome (code commit, split, prompt,
model). The ``run`` command refuses to start unless the world still matches it.
"""
from __future__ import annotations

import json
import platform
import subprocess  # noqa: S404
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from benchmarks.vmme.data import Question, VideoMeta
from benchmarks.vmme.prepare import Prepared
from benchmarks.vmme.scoring import prompt_hash

__all__ = ["DEFAULT_SEED", "SYSTEM_PROMPT", "FreezeError", "Paths", "append_history",
           "changed_since", "check_freeze", "current_inputs", "dirty_files", "git_head",
           "load_history", "load_prepared", "load_selection", "make_freeze", "remaining_seconds",
           "save_selection", "split_checksum"]

SYSTEM_PROMPT = ("You answer multiple-choice questions about a video. Your final reply must be "
                 "only the letter of the correct option.")
DEFAULT_SEED = 20261108


class FreezeError(RuntimeError):
    """The run is not allowed to start because the frozen conditions no longer hold."""


@dataclass(frozen=True)
class Paths:
    """Where a stage keeps its files. ``results`` is committed; ``work`` is git-ignored."""

    results: Path
    work: Path
    published: Path

    @property
    def selection(self) -> Path:
        return self.results / "selection.json"

    @property
    def split(self) -> Path:
        return self.results / "split.json"

    @property
    def freeze(self) -> Path:
        return self.results / "freeze.json"

    @property
    def results_jsonl(self) -> Path:
        return self.results / "results.jsonl"

    @property
    def summary(self) -> Path:
        return self.results / "run_summary.json"

    @property
    def history(self) -> Path:
        return self.results / "run_history.jsonl"

    @property
    def progress(self) -> Path:
        return self.results / "progress.json"

    @property
    def report(self) -> Path:
        return self.results / "report.md"

    @property
    def csv(self) -> Path:
        return self.results / "results.csv"

    @property
    def pilot(self) -> Path:
        return self.results / "pilot"


def _question_dict(q: Question) -> dict[str, Any]:
    return {"question_id": q.question_id, "task_type": q.task_type, "question": q.question,
            "options": list(q.options), "answer": q.answer}


def save_selection(path: Path, videos: Sequence[VideoMeta], durations: Mapping[str, float],
                   excluded: Mapping[str, str], rng: tuple[float, float],
                   duration_class: str) -> None:
    """Write the selected videos (with their questions) and every exclusion."""
    body = {
        "range": list(rng), "class": duration_class, "excluded": dict(sorted(excluded.items())),
        "videos": [{"video_key": v.video_key, "youtube_id": v.youtube_id, "url": v.url,
                    "domain": v.domain, "sub_category": v.sub_category,
                    "duration_class": v.duration_class, "duration_s": durations.get(v.video_key),
                    "questions": [_question_dict(q) for q in v.questions]}
                   for v in sorted(videos, key=lambda x: x.video_key)],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body, indent=1), encoding="utf-8")


def load_selection(path: Path) -> tuple[list[VideoMeta], dict[str, float], dict[str, str],
                                        tuple[float, float]]:
    """``(videos, durations, excluded, range)`` as written by :func:`save_selection`."""
    data = json.loads(path.read_text(encoding="utf-8"))
    videos: list[VideoMeta] = []
    durations: dict[str, float] = {}
    for v in data["videos"]:
        questions = tuple(
            Question(q["question_id"], v["video_key"], v["youtube_id"], q["task_type"],
                     q["question"], tuple(q["options"]), q["answer"]) for q in v["questions"])
        videos.append(VideoMeta(v["video_key"], v["youtube_id"], v["url"], v["domain"],
                                v["sub_category"], v["duration_class"], questions))
        if v.get("duration_s") is not None:
            durations[v["video_key"]] = float(v["duration_s"])
    low, high = data["range"]
    return videos, durations, dict(data["excluded"]), (float(low), float(high))


def load_prepared(work: Path) -> dict[str, Prepared]:
    """Every video prepared so far, from ``work/prepared/*/prepared.json``."""
    found: dict[str, Prepared] = {}
    for marker in sorted((work / "prepared").glob("*/prepared.json")):
        try:
            prepared = Prepared.from_dict(json.loads(marker.read_text(encoding="utf-8")))
        except (OSError, ValueError, KeyError):
            continue
        found[prepared.video_key] = prepared
    return found


def split_checksum(path: Path) -> str:
    """The checksum stored in a split file (verification is :func:`load_split`'s job)."""
    return str(json.loads(path.read_text(encoding="utf-8"))["checksum"])


def _git(repo: Path, *args: str) -> str:
    done = subprocess.run(["git", "-C", str(repo), *args], capture_output=True,  # noqa: S603, S607
                          text=True, check=True, timeout=60)
    return done.stdout.strip()


def git_head(repo: Path) -> str:
    return _git(repo, "rev-parse", "HEAD")


def _relative(repo: Path, path: Path) -> str:
    return str(path.resolve().relative_to(repo.resolve()))


def dirty_files(repo: Path, exclude: Path | None = None) -> list[str]:
    """Uncommitted changes, ignoring everything under ``exclude`` (the results folder)."""
    spec = ["--", "."] + ([f":(exclude){_relative(repo, exclude)}"] if exclude else [])
    out = _git(repo, "status", "--porcelain", *spec)
    return [line for line in out.splitlines() if line.strip()]


def changed_since(repo: Path, commit: str, exclude: Path | None = None) -> list[str]:
    """Files changed between ``commit`` and ``HEAD``, ignoring the results folder."""
    prefix = _relative(repo, exclude) + "/" if exclude else None
    out = _git(repo, "diff", "--name-only", f"{commit}..HEAD")
    return [f for f in out.splitlines() if not (prefix and f.startswith(prefix))]


_INPUT_LABELS = {
    "selection_sha256": "the selection file (questions, answers, exclusions)",
    "published_sha256": "the published-results registry",
    "prepared_sha256": "the prepared video data (re-run `prepare` after tuning, then freeze)",
    "effort": "the effort level", "timeout_s": "the per-run timeout",
    "whisper_model": "the Whisper model", "claude_version": "the claude CLI version",
    "video_lens_variant": "the video_lens prompt variant",
}


def _sha256_file(path: Path) -> str:
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else "missing"


def current_inputs(paths: Paths, prepared: Mapping[str, Prepared], *, effort: str,
                   timeout_s: int, whisper_model: str, claude_version: str,
                   variant: str = "watch") -> dict[str, str]:
    """Everything beyond code, split, prompt and model that the freeze pins.

    A non-default ``variant`` of the video_lens prompt is recorded; the default is left out so
    freezes written before the variant existed compare equal.
    """
    import hashlib
    manifest = sorted((p.video_key, p.k, p.video_lens_frames, p.video_lens_video_id, p.speech,
                       round(p.duration, 2)) for p in prepared.values())
    return {
        "selection_sha256": _sha256_file(paths.selection),
        "published_sha256": _sha256_file(paths.published),
        "prepared_sha256": hashlib.sha256(json.dumps(manifest).encode()).hexdigest(),
        "effort": effort, "timeout_s": str(timeout_s), "whisper_model": whisper_model,
        "claude_version": claude_version,
        **({"video_lens_variant": variant} if variant != "watch" else {}),
    }


def make_freeze(*, head: str, split_sum: str, model: str, schedule_seed: int, max_hours: float,
                inputs: Mapping[str, str]) -> dict[str, Any]:
    """The record written by ``freeze``."""
    import hashlib
    return {
        "git_commit": head, "split_checksum": split_sum,
        "prompt_hash": prompt_hash(inputs.get("video_lens_variant", "watch")),
        "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
        "model": model, "schedule_seed": schedule_seed, "max_hours": max_hours, **inputs,
        "python": sys.version.split()[0], "platform": platform.platform(),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def check_freeze(paths: Paths, model: str, *, dirty: Sequence[str],
                 code_changes: Sequence[str], inputs: Mapping[str, str]) -> dict[str, Any]:
    """Return the freeze record, or raise :class:`FreezeError` saying what no longer matches."""
    import hashlib
    if not paths.freeze.exists():
        raise FreezeError("there is no freeze record; run `freeze` first")
    freeze: dict[str, Any] = json.loads(paths.freeze.read_text(encoding="utf-8"))
    if dirty:
        raise FreezeError(f"uncommitted changes since the freeze: {', '.join(dirty[:5])}")
    if code_changes:
        raise FreezeError("code changed since the freeze commit: " + ", ".join(code_changes[:5]))
    if not paths.split.exists() or split_checksum(paths.split) != freeze["split_checksum"]:
        raise FreezeError("the split no longer matches the frozen checksum")
    if prompt_hash(str(freeze.get("video_lens_variant", "watch"))) != freeze["prompt_hash"]:
        raise FreezeError("the prompt changed since the freeze")
    if hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest() != freeze["system_prompt_sha256"]:
        raise FreezeError("the system prompt changed since the freeze")
    if model != freeze["model"]:
        raise FreezeError(f"model {model!r} differs from the frozen model {freeze['model']!r}")
    for key, label in _INPUT_LABELS.items():
        if str(inputs.get(key)) != str(freeze.get(key)):
            raise FreezeError(f"{label} differs from the freeze ({key})")
    return freeze


def load_history(path: Path) -> list[dict[str, Any]]:
    """Every ``run`` invocation so far, oldest first."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return []
    entries: list[dict[str, Any]] = []
    for line in lines:
        try:
            entries.append(json.loads(line))
        except ValueError:
            continue
    return entries


def append_history(path: Path, entry: Mapping[str, Any]) -> None:
    """Append one invocation (with a start/finish stamp); the file is never rewritten."""
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"started": datetime.now(UTC).isoformat(timespec="seconds"), **entry}
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


def remaining_seconds(max_hours: float, history: Sequence[Mapping[str, Any]]) -> float:
    """The frozen time budget minus time already used by earlier invocations."""
    used = sum(float(h.get("elapsed_s", 0.0)) for h in history)
    return max(0.0, max_hours * 3600 - used)
