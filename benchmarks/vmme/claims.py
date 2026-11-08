"""Pre-registered claim verdicts, computed from intervals and never written by hand.

Against another arm: ``better`` only if the paired 95% interval excludes zero in video_lens's
favour; ``worse`` if it excludes zero against; otherwise ``not distinguishable``.
Against a published number: ``clearly better`` if the lower end of video_lens's interval is
above it, ``better`` if only the point estimate is, ``worse`` if even the upper end is below,
otherwise ``not distinguishable``. The wider of the Wilson and the video-cluster interval is
used, so the claim never leans on the narrower one.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from benchmarks.vmme.published import PublishedResult
from benchmarks.vmme.runner import Arm
from benchmarks.vmme.stats import Accuracy, Paired

__all__ = ["Claim", "Verdict", "compare_arms", "compare_published", "evaluate_claims"]

Verdict = Literal["clearly better", "better", "not distinguishable", "worse", "clearly worse"]
_COMPARED_SPLIT = "medium"
_ALPHA = 0.05
# Which published setting each arm is comparable with: video_lens (and the speech arm) get the
# video's speech, matching the "with subtitles" rows; the frames-only arm matches "without".
_MATCHES: tuple[tuple[Arm, str], ...] = (("video_lens", "subtitles"), ("uniform", "no_subtitles"))


@dataclass(frozen=True)
class Claim:
    """A sentence about how video_lens compares, with its verdict."""

    text: str
    verdict: Verdict


def _arm_claim(arm: Arm, p: Paired) -> Claim:
    """Needs BOTH the video-resampled interval to exclude zero AND an exact McNemar p < 0.05."""
    significant = p.p_mcnemar < _ALPHA
    if p.diff_lo > 0 and significant:
        verdict: Verdict = "better"
    elif p.diff_hi < 0 and significant:
        verdict = "worse"
    else:
        verdict = "not distinguishable"
    text = (f"video_lens vs {arm}: {p.diff * 100:+.1f} points "
            f"(95% CI {p.diff_lo * 100:+.1f} to {p.diff_hi * 100:+.1f}; {p.n} paired questions; "
            f"video_lens only {p.a_only}, {arm} only {p.b_only}; McNemar p={p.p_mcnemar:.3f})")
    return Claim(text, verdict)


def _published_claim(arm: Arm, ours: Accuracy, row: PublishedResult) -> Claim:
    """Symmetric: above/below by the point estimate, 'clearly' when the whole interval is."""
    lo, hi = min(ours.lo, ours.c_lo) * 100, max(ours.hi, ours.c_hi) * 100
    point = ours.p * 100
    if lo > row.accuracy:
        verdict: Verdict = "clearly better"
    elif hi < row.accuracy:
        verdict = "clearly worse"
    elif point > row.accuracy:
        verdict = "better"
    elif point < row.accuracy:
        verdict = "worse"
    else:
        verdict = "not distinguishable"
    setting = "with subtitles" if row.setting == "subtitles" else "without subtitles"
    text = (f"{arm} {point:.1f}% (95% CI {lo:.1f} to {hi:.1f}) vs {row.model} "
            f"({row.paper}, {row.venue} {row.year}) {row.accuracy:.1f}% on the medium split "
            f"{setting}, in a different setup (see the caveat)")
    return Claim(text, verdict)


def compare_arms(paired_vs: Mapping[Arm, Paired]) -> list[Claim]:
    """One claim per other arm, in arm-name order."""
    return [_arm_claim(arm, p) for arm, p in sorted(paired_vs.items())]


def compare_published(acc: Mapping[Arm, Accuracy],
                      published: Sequence[PublishedResult]) -> list[Claim]:
    """Each arm against the published medium-split rows of the setting it matches."""
    claims: list[Claim] = []
    for arm, setting in _MATCHES:
        ours = acc.get(arm)
        if ours is None or not ours.n:
            continue
        claims += [_published_claim(arm, ours, row) for row in published
                   if row.split == _COMPARED_SPLIT and row.setting == setting]
    return claims


def evaluate_claims(acc: Mapping[Arm, Accuracy], paired_vs: Mapping[Arm, Paired],
                    published: Sequence[PublishedResult]) -> list[Claim]:
    """Verdicts against each other arm and each matching published medium-split result."""
    return compare_arms(paired_vs) + compare_published(acc, published)
