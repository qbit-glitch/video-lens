"""Pieces of an evidence answer: text units, nearby snippets, resolution tiers, fenced text."""
from __future__ import annotations

from collections.abc import Mapping, Sequence

from video_lens.index.layers import IndexFiles
from video_lens.index.models import TextUnit
from video_lens.index.text_rank import rank_units, speech_units
from video_lens.models import VideoRecord
from video_lens.security import untrusted_block
from video_lens.timeline import fmt_time

__all__ = ["KINDS", "load_units", "render_snippets", "screen_search", "snippets",
           "tier_widths"]

KINDS = ("speech", "ocr", "caption")
_LABEL = {"speech": "transcript", "ocr": "ocr", "caption": "caption"}
_PER_KIND = 2
_FULL_WIDTH_HITS = 2  # the first hits are shown at full width, the rest smaller
_TIER_RATIO = 0.55
_MIN_WIDTH = 160


def load_units(rec: VideoRecord, files: IndexFiles) -> dict[str, list[TextUnit]]:
    """Every text unit available for a video, by kind (missing or stale layers give empty lists)."""
    ocr = files.load_text("ocr", rec.options_fp)
    captions = files.load_text("captions", rec.options_fp)
    return {"speech": speech_units(rec),
            "ocr": list(ocr.units) if ocr else [],
            "caption": list(captions.units) if captions else []}


def tier_widths(n: int, width: int) -> list[int]:
    """Widths for ``n`` images: the first two at ``width``, the rest at 55 % (at least 160)."""
    small = max(_MIN_WIDTH, round(width * _TIER_RATIO))
    return [width if i < _FULL_WIDTH_HITS else small for i in range(n)]


def _short(text: str, max_chars: int) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= max_chars else flat[: max_chars - 1].rstrip() + "…"


def snippets(units_by_kind: Mapping[str, Sequence[TextUnit]], t: float, radius: float,
             max_chars: int = 240) -> list[tuple[str, str]]:
    """``(kind, text)`` for units overlapping ``[t - radius, t + radius]``: nearest two per kind."""
    found: list[tuple[str, str]] = []
    for kind in KINDS:
        near = [u for u in units_by_kind.get(kind, ())
                if u.end >= t - radius and u.t <= t + radius]
        near.sort(key=lambda u: abs((u.t + u.end) / 2.0 - t))
        found += [(kind, _short(u.text, max_chars)) for u in near[:_PER_KIND]]
    return found


def render_snippets(snips: Sequence[tuple[str, str]]) -> str:
    """Snippets as text, one untrusted-content fence per kind (all of it is video-authored)."""
    blocks = []
    for kind in KINDS:
        texts = [text for k, text in snips if k == kind]
        if texts:
            blocks.append(untrusted_block(_LABEL[kind], "\n".join(texts)))
    return "\n".join(blocks)


def screen_search(units: Mapping[str, Sequence[TextUnit]], query: str, scope: str,
                  max_results: int, indexed: bool) -> str:
    """``video_search`` for ``scope`` ``screen`` (OCR + captions) or ``all`` (plus speech)."""
    kinds = ("ocr", "caption") if scope == "screen" else KINDS
    pool = [u for kind in kinds for u in units.get(kind, ())]
    if scope == "screen" and not indexed:
        return ("On-screen text and captions are not indexed for this video yet "
                "(call video_index with layers='text' or 'full' to build them).")
    hits = rank_units(pool, query, max_results)
    if not hits:
        where = "on-screen text and captions" if scope == "screen" else "any indexed text"
        return f"No matches for {query!r} in {where}."
    blocks = []
    for kind in KINDS:
        lines = [f"[{fmt_time(u.t)}] {_short(u.text, 240)}" for u, _ in hits if u.kind == kind]
        if lines:
            blocks.append(untrusted_block(_LABEL[kind], "\n".join(lines)))
    return f"{len(hits)} match(es):\n" + "\n".join(blocks)
