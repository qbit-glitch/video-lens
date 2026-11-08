"""Combine visual and text evidence into ranked moments, and decide how many images to show."""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from video_lens.errors import InvalidArgument
from video_lens.index.models import Moment, TextUnit

__all__ = ["Route", "fuse", "route"]

_BASE_IMAGES = {"low": 3, "normal": 6, "high": 10}
_SPEECH_IMAGES = 2
_SPEECH = re.compile(r"\b(say|says|said|saying|mention(?:s|ed)?|quote[ds]?|narrator|speaker|"
                     r"announce[sd]?|talk(?:s|ed)? about|according to)\b", re.IGNORECASE)
_TEMPORAL = re.compile(r"\b(before|after|first|last|order|sequence|then|finally|"
                       r"how many times|how many steps)\b", re.IGNORECASE)
_SOURCE_ORDER = ("visual", "speech", "ocr", "caption")


@dataclass(frozen=True)
class Route:
    """How a question is best answered: ``kind`` (speech|temporal|visual) and the image count."""

    kind: str
    images: int


def route(question: str, has_speech: bool, budget: str = "normal") -> Route:
    """A deterministic heuristic, not a model: speech questions need few images, temporal ones
    need coverage in time order, everything else gets the full image budget."""
    if budget not in _BASE_IMAGES:
        raise InvalidArgument(f"unknown budget: {budget!r}", hint="Use low, normal, or high.")
    base = _BASE_IMAGES[budget]
    if has_speech and _SPEECH.search(question):
        return Route("speech", min(_SPEECH_IMAGES, base))
    if _TEMPORAL.search(question):
        return Route("temporal", base)
    return Route("visual", base)


def _anchor(unit: TextUnit) -> float:
    """Where a text unit points in time: the middle of speech, the frame time for screen text."""
    return (unit.t + unit.end) / 2.0 if unit.kind == "speech" else unit.t


@dataclass
class _Cluster:
    t: float
    score: float
    sources: set[str]
    option: int | None


def fuse(visual: Sequence[Moment], text_hits: Mapping[str, Sequence[tuple[TextUnit, float]]],
         merge_gap: float, k: int, rrf_k: int = 60) -> list[Moment]:
    """Reciprocal rank fusion over the visual list and each text list (each best first).

    Every item scores ``1 / (rrf_k + rank)``; items within ``merge_gap`` seconds of an
    already-kept moment join it, adding their score and source. Agreement between kinds of
    evidence therefore beats a single strong signal. Returns the best ``k`` moments.
    """
    items: list[tuple[float, float, str, int | None]] = []
    for rank, moment in enumerate(visual, start=1):
        items.append((1.0 / (rrf_k + rank), moment.t, "visual", moment.option))
    for kind, hits in text_hits.items():
        for rank, (unit, _score) in enumerate(hits, start=1):
            items.append((1.0 / (rrf_k + rank), _anchor(unit), kind, None))
    clusters: list[_Cluster] = []
    for score, t, source, option in sorted(items, key=lambda i: -i[0]):
        home = next((c for c in clusters if abs(c.t - t) <= merge_gap), None)
        if home is None:
            clusters.append(_Cluster(t, score, {source}, option))
            continue
        home.score += score
        home.sources.add(source)
        if source == "visual" and home.option is None:
            home.option = option
    clusters.sort(key=lambda c: -c.score)
    return [Moment(c.t, c.score, tuple(s for s in _SOURCE_ORDER if s in c.sources), c.option)
            for c in clusters[:max(0, k)]]
