"""Tests for the pre-registered claim verdicts."""
from __future__ import annotations

import pytest

from benchmarks.vmme.claims import Claim, evaluate_claims
from benchmarks.vmme.published import PublishedResult
from benchmarks.vmme.runner import Arm
from benchmarks.vmme.stats import Accuracy, Paired


def acc(p: float, lo: float, hi: float, n: int = 100) -> Accuracy:
    return Accuracy(round(p * n), n, p, lo, hi, 0, lo, hi)


def pair(diff: float, lo: float, hi: float, n: int = 100, p: float = 0.01) -> Paired:
    return Paired(n, 20, 10, 40, 30, diff, lo, hi, p)


def pub(accuracy: float, split: str = "medium", setting: str = "subtitles") -> PublishedResult:
    return PublishedResult("M", "Paper", "ICML", 2025, split, setting, accuracy,
                           "https://example.com", f"scores {accuracy}", "2026-11-08",
                           locator="Table 1")


@pytest.mark.parametrize(("lo", "hi", "verdict"), [
    (0.02, 0.10, "better"), (-0.02, 0.10, "not distinguishable"),
    (0.0, 0.08, "not distinguishable"),
    (-0.10, -0.01, "worse"), (-0.10, 0.0, "not distinguishable"),
])
def test_verdict_against_another_arm_follows_the_interval(lo: float, hi: float,
                                                          verdict: str) -> None:
    claims = evaluate_claims({"video_lens": acc(0.6, 0.5, 0.7)},
                             {"uniform": pair((lo + hi) / 2, lo, hi)}, [])
    (claim,) = claims
    assert claim.verdict == verdict and "uniform" in claim.text


@pytest.mark.parametrize(("published", "verdict"), [
    (50.0, "clearly better"),      # our lower bound 55 > 50
    (57.0, "better"),              # point 60 > 57 but the lower bound 55 <= 57
    (60.0, "not distinguishable"), # equal
    (65.0, "worse"),               # point 60 below 65, but the upper bound 70 reaches it
    (75.0, "clearly worse"),       # our upper bound 70 < 75
])
def test_verdict_against_a_published_number_follows_the_interval(published: float,
                                                                 verdict: str) -> None:
    claims = evaluate_claims({"video_lens": acc(0.60, 0.55, 0.70)}, {}, [pub(published)])
    (claim,) = claims
    assert claim.verdict == verdict
    assert "Paper" in claim.text and f"{published:.1f}" in claim.text


def test_the_wider_of_the_two_intervals_is_used() -> None:
    narrow_wilson = Accuracy(60, 100, 0.60, 0.58, 0.62, 0, 0.45, 0.75)  # cluster is wider
    (claim,) = evaluate_claims({"video_lens": narrow_wilson}, {}, [pub(50.0)])
    assert claim.verdict == "better"  # lower bound 45 (cluster) < 50, though Wilson said 58 > 50


def test_only_medium_split_results_are_compared() -> None:
    claims = evaluate_claims({"video_lens": acc(0.6, 0.55, 0.7)}, {},
                             [pub(50.0, "long"), pub(50.0, "overall"), pub(50.0, "short"),
                              pub(50.0, "medium", "subtitles")])
    assert len(claims) == 1 and "with subtitles" in claims[0].text


def test_losses_and_ties_are_reported_like_wins() -> None:
    claims = evaluate_claims(
        {"video_lens": acc(0.6, 0.55, 0.7)},
        {"blind": pair(0.3, 0.2, 0.4), "uniform": pair(-0.2, -0.3, -0.1),
         "uniform_speech": pair(0.0, -0.05, 0.05, p=0.9)}, [pub(80.0)])
    assert {c.verdict for c in claims} == {"better", "worse", "not distinguishable",
                                           "clearly worse"}
    assert all(isinstance(c, Claim) and c.text for c in claims)


def test_no_video_lens_accuracy_means_no_published_claims() -> None:
    assert evaluate_claims({}, {}, [pub(50.0)]) == []


def test_an_interval_above_zero_is_not_enough_without_a_significant_exact_test() -> None:
    """4 wins and 0 losses can give a bootstrap interval above zero (p=0.125): not a result."""
    (claim,) = evaluate_claims({"video_lens": acc(0.6, 0.5, 0.7)},
                               {"uniform": pair(0.04, 0.01, 0.08, p=0.125)}, [])
    assert claim.verdict == "not distinguishable"
    (loss,) = evaluate_claims({"video_lens": acc(0.6, 0.5, 0.7)},
                              {"uniform": pair(-0.04, -0.08, -0.01, p=0.125)}, [])
    assert loss.verdict == "not distinguishable"


def test_a_tiny_lead_and_a_big_deficit_are_labelled_symmetrically() -> None:
    ours: dict[Arm, Accuracy] = {"video_lens": acc(0.600, 0.55, 0.65)}
    (lead,) = evaluate_claims(ours, {}, [pub(59.9)])
    (deficit,) = evaluate_claims(ours, {}, [pub(61.0)])
    assert (lead.verdict, deficit.verdict) == ("better", "worse")


def test_each_arm_is_compared_only_with_the_setting_it_matches() -> None:
    """video_lens uses speech (subtitle rows); the frames-only arm matches no-subtitle rows."""
    accs: dict[Arm, Accuracy] = {"video_lens": acc(0.60, 0.55, 0.65),
                                 "uniform": acc(0.40, 0.35, 0.45)}
    claims = evaluate_claims(accs, {}, [pub(50.0, setting="subtitles"),
                                        pub(50.0, setting="no_subtitles")])
    by_text = {c.text.split(" ")[0]: c for c in claims}
    assert set(by_text) == {"video_lens", "uniform"}
    lens, frames = by_text["video_lens"], by_text["uniform"]
    assert lens.verdict == "clearly better" and "with subtitles" in lens.text
    assert frames.verdict == "clearly worse" and "without subtitles" in frames.text
