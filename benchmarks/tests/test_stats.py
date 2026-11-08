"""Tests for the statistics: intervals, paired comparison, breakdowns."""
from __future__ import annotations

import pytest

from benchmarks.vmme.data import Question
from benchmarks.vmme.runner import RunResult
from benchmarks.vmme.stats import accuracy, breakdown, mcnemar_exact, paired, wilson


def res(qid: str, arm: str, correct: bool = True, valid: bool = True, t: float = 1.0,
        **kw: object) -> RunResult:
    base: dict[str, object] = dict(
        question_id=qid, arm=arm, text="x", letter="A" if valid else None, valid=valid,
        correct=correct and valid, turns=1, seconds=1.0, input_tokens=1, output_tokens=1,
        cache_read_tokens=0, cache_write_tokens=0, cost_list_usd=None, isolation_problems=(),
        error=None, limit_reset=None, attempt=1, finished_at=t)
    base.update(kw)
    return RunResult(**base)  # type: ignore[arg-type]


def test_wilson_matches_known_values() -> None:
    lo, hi = wilson(50, 100)
    assert (lo, hi) == pytest.approx((0.4038, 0.5962), abs=1e-3)
    lo, hi = wilson(0, 10)
    assert lo == 0.0 and hi == pytest.approx(0.2775, abs=1e-3)
    lo, hi = wilson(10, 10)
    assert hi == pytest.approx(1.0) and lo == pytest.approx(0.7225, abs=1e-3)
    assert wilson(0, 0) == (0.0, 1.0)


def test_mcnemar_exact_known_values() -> None:
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 0) == pytest.approx(0.0625)
    assert mcnemar_exact(0, 5) == pytest.approx(0.0625)
    assert mcnemar_exact(3, 3) == 1.0
    assert mcnemar_exact(10, 2) == pytest.approx(0.03857, abs=1e-4)


def test_accuracy_counts_invalid_as_wrong_and_reports_them() -> None:
    results = [res("001-1", "blind"), res("001-2", "blind", correct=False),
               res("001-3", "blind", valid=False), res("002-1", "blind")]
    acc = accuracy(results, "blind")
    assert (acc.k, acc.n, acc.invalid) == (2, 4, 1) and acc.p == 0.5
    assert acc.lo < 0.5 < acc.hi and acc.c_lo <= acc.p <= acc.c_hi


def test_results_with_isolation_problems_errors_and_limits_are_excluded() -> None:
    results = [res("001-1", "blind"),
               res("001-2", "blind", isolation_problems=("unexpected tools: Bash",)),
               res("001-3", "blind", error="timed out"),
               res("002-1", "blind", limit_reset=5.0, error="limit")]
    assert accuracy(results, "blind").n == 1


def test_the_last_usable_attempt_per_question_is_used() -> None:
    results = [res("001-1", "blind", correct=False, error="timed out", t=1.0),
               res("001-1", "blind", correct=False, t=2.0),
               res("001-1", "blind", correct=True, t=3.0)]
    acc = accuracy(results, "blind")
    assert (acc.k, acc.n) == (1, 1)


def test_accuracy_can_be_restricted_to_chosen_questions() -> None:
    results = [res("001-1", "blind"), res("001-2", "blind", correct=False), res("002-1", "blind")]
    acc = accuracy(results, "blind", question_ids={"001-1", "001-2"})
    assert (acc.k, acc.n) == (1, 2)


def test_paired_counts_and_sign() -> None:
    results = [res("001-1", "video_lens"), res("001-1", "uniform", correct=False),   # a only
               res("001-2", "video_lens"), res("001-2", "uniform"),                    # both
               res("001-3", "video_lens", correct=False), res("001-3", "uniform"),     # b only
               res("002-1", "video_lens", correct=False), res("002-1", "uniform", correct=False)]
    p = paired(results, "video_lens", "uniform", seed=1, resamples=500)
    assert (p.n, p.a_only, p.b_only, p.both, p.neither) == (4, 1, 1, 1, 1)
    assert p.diff == 0.0 and p.p_mcnemar == 1.0
    flipped = paired(results, "uniform", "video_lens", seed=1, resamples=500)
    assert (flipped.a_only, flipped.b_only) == (1, 1)


def test_paired_uses_only_questions_both_arms_answered() -> None:
    results = [res("001-1", "video_lens"), res("001-1", "uniform", correct=False),
               res("001-2", "video_lens")]  # no uniform answer for 001-2
    p = paired(results, "video_lens", "uniform", seed=1, resamples=200)
    assert p.n == 1 and p.a_only == 1 and p.diff == 1.0


def test_bootstrap_is_deterministic_for_a_seed_and_brackets_the_diff() -> None:
    results = []
    for v in range(30):
        for j in (1, 2, 3):
            qid = f"{v:03d}-{j}"
            results += [res(qid, "video_lens", correct=(v + j) % 4 != 0),
                        res(qid, "uniform", correct=(v + j) % 3 != 0)]
    a = paired(results, "video_lens", "uniform", seed=7, resamples=2000)
    b = paired(results, "video_lens", "uniform", seed=7, resamples=2000)
    assert a == b and a.diff_lo <= a.diff <= a.diff_hi
    assert a.n == 90 and -1 <= a.diff_lo <= a.diff_hi <= 1


def test_cluster_bootstrap_is_wider_than_treating_questions_as_independent() -> None:
    results = []
    for v in range(40):  # all three questions of a video share one outcome: strongly correlated
        win = v % 2 == 0
        for j in (1, 2, 3):
            qid = f"{v:03d}-{j}"
            results += [res(qid, "video_lens", correct=win), res(qid, "uniform", correct=False)]
    by_video = paired(results, "video_lens", "uniform", seed=3, resamples=3000)
    own = {r.question_id: r.question_id for r in results}
    by_question = paired(results, "video_lens", "uniform", seed=3, resamples=3000, groups=own)
    assert (by_video.diff_hi - by_video.diff_lo) > 1.2 * (by_question.diff_hi - by_question.diff_lo)


def test_an_obvious_win_has_an_interval_above_zero_and_a_tiny_p() -> None:
    results = []
    for v in range(40):
        for j in (1, 2, 3):
            qid = f"{v:03d}-{j}"
            results += [res(qid, "video_lens"), res(qid, "uniform", correct=(v + j) % 3 == 0)]
    p = paired(results, "video_lens", "uniform", seed=1, resamples=2000)
    assert p.diff_lo > 0 and p.p_mcnemar < 0.001


def question(qid: str, task: str, domain: str = "Knowledge") -> Question:
    return Question(qid, qid.split("-")[0], "y", task, "Q?", ("A. a", "B. b"), "A")


def test_breakdown_flags_small_groups() -> None:
    qs = {f"{i:03d}-1": question(f"{i:03d}-1", "OCR" if i < 12 else "Counting") for i in range(15)}
    results = [res(qid, "blind", correct=i % 2 == 0) for i, qid in enumerate(qs)]
    rows = {r.group: r for r in breakdown(results, qs, "blind", lambda q: q.task_type, min_n=10)}
    assert rows["OCR"].n == 12 and not rows["OCR"].too_few
    assert rows["Counting"].n == 3 and rows["Counting"].too_few
    assert 0 <= rows["OCR"].lo <= rows["OCR"].p <= rows["OCR"].hi <= 1


def test_cluster_interval_is_wider_than_wilson_when_videos_are_all_or_nothing() -> None:
    """With 40 videos whose three questions share one outcome, Wilson (which assumes 120
    independent questions) is too narrow; the cluster interval must be wider."""
    results = []
    for v in range(40):
        for j in (1, 2, 3):
            results.append(res(f"{v:03d}-{j}", "blind", correct=v % 2 == 0))
    acc = accuracy(results, "blind", seed=2)
    assert (acc.c_hi - acc.c_lo) > 1.3 * (acc.hi - acc.lo)


def test_common_questions_are_those_every_arm_answered() -> None:
    from benchmarks.vmme.runner import ARMS
    from benchmarks.vmme.stats import common_questions
    results = [res("001-1", a) for a in ARMS] + [res("001-2", a) for a in ARMS[:3]]
    results.append(res("001-2", "video_lens", error="claude exited with 1"))  # infra: no data
    assert common_questions(results, ARMS) == {"001-1"}
    assert common_questions([], ARMS) == set()


def test_method_failures_count_as_wrong_answers_in_accuracy() -> None:
    ok = [res(f"{i:03d}-1", "video_lens") for i in range(3)]
    failed = [res(f"{i:03d}-1", "video_lens", valid=False, correct=False,
                  error_kind="method_failure") for i in range(3, 6)]
    acc = accuracy(ok + failed, "video_lens")
    assert (acc.k, acc.n, acc.invalid) == (3, 6, 3)
