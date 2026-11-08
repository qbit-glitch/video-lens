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
    tokens = normalize_text(query).split()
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
    ranked = sorted((i for i, sc in enumerate(scores) if sc > 0),
                    key=lambda i: (-scores[i], units[i].t))
    return [(units[i], scores[i]) for i in ranked[:k]]
