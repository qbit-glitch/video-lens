"""BM25 retrieval over time-anchored text: speech, on-screen text and captions."""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence

from video_lens.index.models import TextUnit
from video_lens.models import VideoRecord
from video_lens.timeline import UNSPACED, normalize_text

__all__ = ["rank_units", "speech_units"]

_K1 = 1.5
_B = 0.75
_MIN_PREFIX = 3  # a query word also matches longer words it starts, from this length
_CUTOFF = 0.25  # hits scoring below this share of the best hit are noise
_MAX_QUERY_TOKENS = 32
# Function words say nothing about where a moment is; without dropping them every question
# matches every transcript line that contains "the" or "at".
_STOPWORDS = frozenset(
    "a about above after again against all am an and any are as at be because been before being "
    "below between both but by can could did do does doing down during each few for from further "
    "had has have having he her here hers him his how i if in into is it its just me more most "
    "my no nor not now of off on once only or other our out over own same she should so some "
    "such than that the their them then there these they this those through to too under until "
    "up very was we were what when where which while who whom why will with would you your".split())


def _query_tokens(query: str) -> list[str]:
    """Content words of ``query``: no function words or single letters, no repeats."""
    seen: dict[str, None] = {}
    for token in normalize_text(query).split():
        if UNSPACED.search(token):
            seen[token] = None
        elif len(token) > 1 and token not in _STOPWORDS:
            seen[token] = None
    return list(seen)[:_MAX_QUERY_TOKENS]


def speech_units(rec: VideoRecord) -> list[TextUnit]:
    """The transcript as text units (kind ``speech``)."""
    return [TextUnit(s.start, s.end, "speech", " ".join(s.text.split()))
            for s in sorted(rec.transcript.segments, key=lambda s: s.start)]


def _term_frequency(token: str, counts: Counter[str], text: str) -> int:
    if UNSPACED.search(token):
        return text.count(token)
    total = counts.get(token, 0)
    if len(token) >= _MIN_PREFIX:
        total += sum(c for w, c in counts.items() if w != token and w.startswith(token))
    return total


def rank_units(units: Sequence[TextUnit], query: str,
               k: int) -> list[tuple[TextUnit, float]]:
    """The ``k`` best-matching units, best first (ties by time); only units that match.

    Words match whole words or, from three letters, the start of longer words; text in
    scripts written without spaces (Chinese, Japanese, Thai...) matches by substring.
    """
    tokens = _query_tokens(query)
    if not tokens or not units or k <= 0:
        return []
    texts = [normalize_text(u.text) for u in units]
    counts = [Counter(t.split()) for t in texts]
    lengths = [sum(c.values()) for c in counts]
    avg = max(1.0, sum(lengths) / len(units))
    scores = [0.0] * len(units)
    for token in tokens:
        tfs = [_term_frequency(token, counts[i], texts[i]) for i in range(len(units))]
        df = sum(1 for tf in tfs if tf)
        if df == 0:
            continue
        idf = math.log(1.0 + (len(units) - df + 0.5) / (df + 0.5))
        for i, tf in enumerate(tfs):
            if tf:
                norm = tf + _K1 * (1.0 - _B + _B * lengths[i] / avg)
                scores[i] += idf * tf * (_K1 + 1.0) / norm
    floor = _CUTOFF * max(scores)
    ranked = sorted((i for i, sc in enumerate(scores) if sc > 0 and sc >= floor),
                    key=lambda i: (-scores[i], units[i].t))
    return [(units[i], scores[i]) for i in ranked[:k]]
