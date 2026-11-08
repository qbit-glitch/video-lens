"""Statistics: accuracy with intervals, paired comparison between arms, breakdowns.

The three questions on a video are not independent, so every interval that matters for a claim
is a **cluster bootstrap over videos** (Wilson intervals, which ignore that, are reported next
to them for reference). Invalid answers count as wrong and are reported separately.
"""
from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from benchmarks.vmme.data import Question
from benchmarks.vmme.runner import Arm, RunResult

__all__ = ["Accuracy", "BreakdownRow", "Paired", "accuracy", "breakdown", "common_questions",
           "mcnemar_exact", "paired", "usable_by_question", "wilson"]

_RESAMPLES = 10_000


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for ``k`` successes in ``n`` trials."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the two discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    low = min(b, c)
    tail = sum(math.comb(n, i) for i in range(low + 1)) / 2**n
    return float(min(1.0, 2 * tail))


def _group_of(question_id: str) -> str:
    """Video-MME ids look like ``001-1``: the part before the last dash names the video."""
    return question_id.rsplit("-", 1)[0]


def usable_by_question(results: Sequence[RunResult], arm: Arm) -> dict[str, RunResult]:
    """The latest usable result per question for ``arm``.

    Usable means no isolation problem, no infrastructure error, and no usage-limit stop.
    """
    best: dict[str, RunResult] = {}
    for r in results:
        if r.arm != arm or r.isolation_problems or r.error is not None or r.limit_reset:
            continue
        if r.question_id not in best or r.finished_at >= best[r.question_id].finished_at:
            best[r.question_id] = r
    return best


def common_questions(results: Sequence[RunResult], arms: Sequence[Arm]) -> set[str]:
    """Questions on which every arm has a usable result (method failures count as usable)."""
    per_arm = [set(usable_by_question(results, arm)) for arm in arms]
    return set.intersection(*per_arm) if per_arm else set()


def _cluster_interval(values: Mapping[str, float], groups: Mapping[str, str], seed: int,
                      resamples: int) -> tuple[float, float]:
    """95% percentile interval of the mean of ``values``, resampling whole groups."""
    by_group: dict[str, list[float]] = defaultdict(list)
    for qid, value in values.items():
        by_group[groups.get(qid, _group_of(qid))].append(value)
    if not by_group:
        return (0.0, 0.0)
    sums = np.array([sum(v) for v in by_group.values()], dtype=float)
    counts = np.array([len(v) for v in by_group.values()], dtype=float)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(sums), size=(resamples, len(sums)))
    means = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return (float(lo), float(hi))


@dataclass(frozen=True)
class Accuracy:
    """Accuracy of one arm: Wilson interval (lo, hi) and cluster-bootstrap interval (c_lo, c_hi)."""

    k: int
    n: int
    p: float
    lo: float
    hi: float
    invalid: int
    c_lo: float
    c_hi: float


def accuracy(results: Sequence[RunResult], arm: Arm,
             question_ids: Collection[str] | None = None, seed: int = 0,
             resamples: int = _RESAMPLES) -> Accuracy:
    """Accuracy of ``arm`` over its usable results (optionally only ``question_ids``)."""
    latest = usable_by_question(results, arm)
    if question_ids is not None:
        latest = {q: r for q, r in latest.items() if q in question_ids}
    n = len(latest)
    k = sum(r.correct for r in latest.values())
    invalid = sum(not r.valid for r in latest.values())
    lo, hi = wilson(k, n)
    values = {q: float(r.correct) for q, r in latest.items()}
    c_lo, c_hi = _cluster_interval(values, {}, seed, resamples) if n else (0.0, 1.0)
    return Accuracy(k, n, k / n if n else 0.0, lo, hi, invalid, c_lo, c_hi)


@dataclass(frozen=True)
class Paired:
    """Arm ``a`` against arm ``b`` on the questions both answered."""

    n: int
    a_only: int
    b_only: int
    both: int
    neither: int
    diff: float
    diff_lo: float
    diff_hi: float
    p_mcnemar: float


def paired(results: Sequence[RunResult], a: Arm, b: Arm, seed: int = 0,
           resamples: int = _RESAMPLES, groups: Mapping[str, str] | None = None) -> Paired:
    """``acc(a) - acc(b)`` with a cluster-bootstrap interval and an exact McNemar test."""
    ra, rb = usable_by_question(results, a), usable_by_question(results, b)
    common = sorted(set(ra) & set(rb))
    a_only = sum(ra[q].correct and not rb[q].correct for q in common)
    b_only = sum(rb[q].correct and not ra[q].correct for q in common)
    both = sum(ra[q].correct and rb[q].correct for q in common)
    n = len(common)
    diffs = {q: float(ra[q].correct) - float(rb[q].correct) for q in common}
    lo, hi = _cluster_interval(diffs, groups or {}, seed, resamples) if n else (0.0, 0.0)
    return Paired(n, a_only, b_only, both, n - a_only - b_only - both,
                  (a_only - b_only) / n if n else 0.0, lo, hi, mcnemar_exact(a_only, b_only))


@dataclass(frozen=True)
class BreakdownRow:
    """Accuracy within one group (a task type or a domain)."""

    group: str
    n: int
    p: float
    lo: float
    hi: float
    too_few: bool


def breakdown(results: Sequence[RunResult], questions: Mapping[str, Question], arm: Arm,
              key: Callable[[Question], str], min_n: int = 10) -> list[BreakdownRow]:
    """Accuracy per group of ``key(question)``; groups below ``min_n`` are flagged."""
    buckets: dict[str, list[bool]] = defaultdict(list)
    for qid, r in usable_by_question(results, arm).items():
        if qid in questions:
            buckets[key(questions[qid])].append(r.correct)
    rows = []
    for group in sorted(buckets):
        outcomes = buckets[group]
        k, n = sum(outcomes), len(outcomes)
        lo, hi = wilson(k, n)
        rows.append(BreakdownRow(group, n, k / n, lo, hi, n < min_n))
    return rows
