"""Visual retrieval: turn a question (and answer options) into ranked moments of a video."""
from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from video_lens.index.embed_base import Embedder
from video_lens.index.models import EmbedLayer, Moment

__all__ = ["default_gap", "embedder_understands", "layer_span", "option_queries", "rank_frames",
           "search_visual"]

_QUERY_CHARS = 220  # roughly the 64 tokens SigLIP's text tower reads


def _fit_tokens(question: str, option: str, count: Callable[[str], int], limit: int) -> str:
    """``"<question> <option>"`` within ``limit`` tokens, dropping the question's start first."""
    while len(option) > 1 and count(option) > limit:
        option = option[: max(1, int(len(option) * 0.8))]
    head = question
    while head and count(f"{head} {option}") > limit:
        head = head[max(1, len(head) // 10):].lstrip()
    return f"{head} {option}".strip()


def option_queries(question: str, options: Sequence[str], max_chars: int = _QUERY_CHARS,
                   count_tokens: Callable[[str], int] | None = None,
                   max_tokens: int = 64) -> list[str]:
    """One text per option, ``"<question> <option>"``, short enough for the text model.

    The tokenizer cuts the end of an over-long text, so when the pair is too long the start
    of the *question* is dropped instead: the option, which tells the answers apart, survives.
    With ``count_tokens`` the budget is ``max_tokens`` real tokens (scripts other than English
    spend far more tokens per character); without it, ``max_chars`` characters. Without
    options the question is returned as is.
    """
    question = " ".join(question.split())
    if not options:
        return [question]
    queries: list[str] = []
    for option in options:
        flat = " ".join(option.split())
        if count_tokens is not None:
            queries.append(_fit_tokens(question, flat, count_tokens, max_tokens))
            continue
        text = flat[:max_chars]
        room = max_chars - len(text) - 1
        head = question[-room:] if room > 0 else ""
        queries.append(f"{head} {text}".strip())
    return queries


def embedder_understands(embedder: Embedder, texts: Sequence[str]) -> bool:
    """False when the embedder says it cannot read some text (an optional ``understands``)."""
    check = getattr(embedder, "understands", None)
    return True if check is None else all(bool(check(t)) for t in texts)


def layer_span(layer: EmbedLayer) -> float:
    """Seconds of video the layer covers (at least one sample interval)."""
    if len(layer.times) == 0:
        return layer.interval
    return max(layer.interval, float(layer.times[-1] - layer.times[0]))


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
    counter = getattr(embedder, "count_tokens", None)
    queries = option_queries(question, options, count_tokens=counter,
                             max_tokens=int(getattr(embedder, "max_tokens", 64)))
    vectors = embedder.embed_texts(queries)
    return rank_frames(layer, vectors, k, min_gap, window)
