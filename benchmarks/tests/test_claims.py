"""Tests for the pre-registered claim verdicts."""
from __future__ import annotations

import pytest

from benchmarks.vmme.claims import Claim, evaluate_claims
from benchmarks.vmme.published import PublishedResult
from benchmarks.vmme.stats import Accuracy, Paired


def acc(p: float, lo: float, hi: float, n: int = 100) -> Accuracy:
    return Accuracy(round(p * n), n, p, lo, hi, 0, lo, hi)


def pair(diff: float, lo: float, hi: float, n: int = 100) -> Paired:
    return Paired(n, 20, 10, 40, 30, diff, lo, hi, 0.05)


def pub(accuracy: float, split: str = "medium", setting: str = "no_subtitles") -> PublishedResult:
    return PublishedResult("M", "Paper", "ICML", 2025, split, setting, accuracy,
                           "https://example.com", f"scores {accuracy}", "2026-11-08")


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
    (65.0, "not distinguishable"), # point below, but the upper bound 70 >= 65
    (75.0, "worse"),               # our upper bound 70 < 75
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
    assert len(claims) == 1 and "subtitles" in claims[0].text


def test_losses_and_ties_are_reported_like_wins() -> None:
    claims = evaluate_claims(
        {"video_lens": acc(0.6, 0.55, 0.7)},
        {"blind": pair(0.3, 0.2, 0.4), "uniform": pair(-0.2, -0.3, -0.1),
         "uniform_speech": pair(0.0, -0.05, 0.05)}, [pub(80.0)])
    assert {c.verdict for c in claims} == {"better", "worse", "not distinguishable"}
    assert all(isinstance(c, Claim) and c.text for c in claims)


def test_no_video_lens_accuracy_means_no_published_claims() -> None:
    assert evaluate_claims({}, {}, [pub(50.0)]) == []
