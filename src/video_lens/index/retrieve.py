"""Visual retrieval: turn a question (and answer options) into ranked moments of a video."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from video_lens.index.embed_base import Embedder
from video_lens.index.models import EmbedLayer, Moment

__all__ = ["default_gap", "option_queries", "rank_frames", "search_visual"]

_QUERY_CHARS = 220  # roughly the 64 tokens SigLIP's text tower reads


def option_queries(question: str, options: Sequence[str],
                   max_chars: int = _QUERY_CHARS) -> list[str]:
    """One text per option, ``"<question> <option>"``, kept within ``max_chars``.

    The tokenizer cuts the end of an over-long text, so when the pair is too long the start
    of the *question* is dropped instead: the option, which tells the answers apart, survives.
    Without options the question is returned as is.
    """
    question = " ".join(question.split())
    if not options:
        return [question]
    queries: list[str] = []
    for option in options:
        text = " ".join(option.split())[:max_chars]
        room = max_chars - len(text) - 1
        head = question[-room:] if room > 0 else ""
        queries.append(f"{head} {text}".strip())
    return queries


def default_gap(duration: float, k: int, interval: float) -> float:
    """Minimum spacing between returned moments: spread ``k`` hits over the video."""
    return max(2.0 * interval, duration / (2.0 * max(1, k)))


def rank_frames(layer: EmbedLayer, query_vectors: np.ndarray, k: int, min_gap: float,
                window: tuple[float, float] | None = None) -> list[Moment]:
    """The ``k`` best-matching moments, best first, no two closer than ``min_gap`` seconds.

    A frame's score is its highest cosine similarity over the query rows (one row per answer
    option); ``Moment.option`` is the row that won, or ``None`` for a single query.
    """
    if k <= 0 or len(layer.times) == 0 or len(query_vectors) == 0:
        return []
    sims = layer.vectors.astype(np.float32) @ query_vectors.astype(np.float32).T
    scores = sims.max(axis=1)
    winner = sims.argmax(axis=1)
    allowed = np.ones(len(scores), dtype=bool)
    if window is not None:
        allowed = (layer.times >= window[0]) & (layer.times <= window[1])
    picked: list[int] = []
    for index in np.argsort(-scores, kind="stable"):
        i = int(index)
        if not allowed[i]:
            continue
        if any(abs(float(layer.times[i]) - float(layer.times[j])) < min_gap for j in picked):
            continue
        picked.append(i)
        if len(picked) == k:
            break
    multi = len(query_vectors) > 1
    return [Moment(float(layer.times[i]), float(scores[i]), ("visual",),
                   int(winner[i]) if multi else None) for i in picked]


def search_visual(layer: EmbedLayer, embedder: Embedder, question: str,
                  options: Sequence[str], k: int, min_gap: float,
                  window: tuple[float, float] | None = None) -> list[Moment]:
    """Embed the question (per option) and rank the layer's frames against it."""
    vectors = embedder.embed_texts(option_queries(question, options))
    return rank_frames(layer, vectors, k, min_gap, window)
