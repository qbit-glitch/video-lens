"""Turn a :class:`VideoRecord` into text Claude can read: spans, outline, timeline, search.

Transcript text is attacker-controlled, so every piece of it that is rendered goes through
:func:`video_lens.security.untrusted_block`.
"""
from __future__ import annotations

import math
import re
import unicodedata
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from video_lens.errors import InvalidArgument
from video_lens.models import Frame, Segment, Transcript, VideoRecord
from video_lens.security import untrusted_block

__all__ = ["UNSPACED", "Chapter", "SearchHit", "Span", "build_spans", "fmt_time", "normalize_text",
           "outline", "render_timeline", "search"]

_CHAPTER_SECONDS = 120.0  # roughly one chapter per this much video, up to the caller's cap
_MIN_SPEECH_GAP = 1.0  # pauses shorter than this are not chapter boundaries
_SCENE_WEIGHT = 5.0  # a scene change of score 1.0 counts like a pause this many seconds long
_OPENING_CHARS = 120
_MIN_SPAN = 30.0
_SPANS_PER_RENDER = 150
_FUZZY = 0.8
_HINT_RESERVE = 140
# Scripts written without spaces between words: match inside the text, not at word starts.
UNSPACED = re.compile("[\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3040-\u30ff\u3400-\u9fff"
                       "\uf900-\ufaff]")


def fmt_time(t: float) -> str:
    """``HH:MM:SS`` for a time in seconds (truncated, never rounded up)."""
    whole = max(0, int(t))
    return f"{whole // 3600:02d}:{whole % 3600 // 60:02d}:{whole % 60:02d}"


@dataclass(frozen=True)
class Span:
    """One slice of the timeline: the frames and speech that start inside it."""

    start: float
    end: float
    text: str
    frames: tuple[Frame, ...]
    segments: tuple[Segment, ...] = field(default=())


@dataclass(frozen=True)
class Chapter:
    """A time range of the video with the first words spoken in it."""

    start: float
    end: float
    opening: str
    frame_indices: tuple[int, ...]


@dataclass(frozen=True)
class SearchHit:
    """A transcript match with its neighbours for context."""

    start: float
    end: float
    text: str
    context: str


def _flat(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def build_spans(frames: Sequence[Frame], transcript: Transcript, span_seconds: float) -> list[Span]:
    """Group frames and speech into ``span_seconds`` slices; empty slices are omitted.

    A segment belongs to the slice where it starts.
    """
    if span_seconds <= 0:
        raise InvalidArgument("span_seconds must be positive")
    frame_buckets: dict[int, list[Frame]] = defaultdict(list)
    segment_buckets: dict[int, list[Segment]] = defaultdict(list)
    for frame in frames:
        frame_buckets[int(frame.t // span_seconds)].append(frame)
    for seg in transcript.segments:
        segment_buckets[int(seg.start // span_seconds)].append(seg)
    spans: list[Span] = []
    for key in sorted(set(frame_buckets) | set(segment_buckets)):
        segs = tuple(sorted(segment_buckets.get(key, []), key=lambda s: s.start))
        spans.append(Span(
            start=key * span_seconds,
            end=(key + 1) * span_seconds,
            text=" ".join(_flat(s.text) for s in segs),
            frames=tuple(sorted(frame_buckets.get(key, []), key=lambda f: f.t)),
            segments=segs,
        ))
    return spans


def _candidates(rec: VideoRecord) -> list[tuple[float, float]]:
    """Possible chapter breaks as ``(time, weight)``: speech pauses and scene changes."""
    found: list[tuple[float, float]] = []
    segs = sorted(rec.transcript.segments, key=lambda s: s.start)
    for a, b in zip(segs, segs[1:], strict=False):
        gap = b.start - a.end
        if gap >= _MIN_SPEECH_GAP:
            found.append(((a.end + b.start) / 2, gap))
    found += [(f.t, f.score * _SCENE_WEIGHT) for f in rec.frames if f.kind == "scene"]
    return found


def _boundaries(rec: VideoRecord, count: int) -> list[float]:
    """Pick ``count - 1`` break times near even splits, snapped to the strongest natural breaks."""
    duration = rec.info.duration
    reach = duration / (count * 2)
    candidates = _candidates(rec)
    chosen: list[float] = []
    for k in range(1, count):
        ideal = k * duration / count
        near = [(w, -abs(t - ideal), t) for t, w in candidates if abs(t - ideal) <= reach]
        pick = max(near)[2] if near else ideal
        floor = chosen[-1] if chosen else 0.0
        chosen.append(pick if floor < pick < duration else ideal)
    return chosen


def _opening(rec: VideoRecord, start: float, end: float, last: bool) -> str:
    texts = [_flat(s.text) for s in sorted(rec.transcript.segments, key=lambda s: s.start)
             if start <= s.start < end or (last and s.start >= start)]
    if not texts:
        return "(speech unavailable)" if rec.transcript.speech == "unknown" else "(no speech)"
    joined = " ".join(texts)
    if len(joined) <= _OPENING_CHARS:
        return joined
    return joined[:_OPENING_CHARS].rsplit(" ", 1)[0] + "…"


def outline(rec: VideoRecord, target_chapters: int) -> list[Chapter]:
    """Contiguous chapters covering the whole video; never more than ``target_chapters``."""
    if target_chapters < 1:
        raise InvalidArgument("target_chapters must be at least 1")
    duration = rec.info.duration
    count = max(1, min(target_chapters, math.ceil(duration / _CHAPTER_SECONDS)))
    edges = [0.0, *_boundaries(rec, count), duration]
    chapters: list[Chapter] = []
    for i, (start, end) in enumerate(zip(edges, edges[1:], strict=False)):
        last = i == len(edges) - 2
        indices = tuple(f.index for f in rec.frames
                        if (start <= f.t < end) or (last and f.t >= start)
                        or (i == 0 and f.t < start))
        chapters.append(Chapter(start, end, _opening(rec, start, end, last), indices))
    return chapters


def _span_block(span: Span) -> str:
    lines = [f"## {fmt_time(span.start)}–{fmt_time(span.end)}"]
    lines += [f"frame #{f.index} @{fmt_time(f.t)} {f.kind}" for f in span.frames]
    if span.segments:
        speech = "\n".join(f"[{fmt_time(s.start)}] {_flat(s.text)}" for s in span.segments)
        lines.append(untrusted_block("transcript", speech))
    return "\n".join(lines)


def _hint(next_start: float, end: float) -> str:
    minutes = (end - next_start) / 60
    amount = "less than a minute" if minutes < 1 else f"about {round(minutes)} more minutes"
    return f"[truncated: {amount} of this range not shown; call again with start={int(next_start)}]"


def render_timeline(rec: VideoRecord, start: float, end: float, max_chars: int) -> str:
    """Frames and speech for ``[start, end)`` as text, cut at ``max_chars`` with a resume hint."""
    frames = [f for f in rec.frames if start <= f.t <= end]
    segments = tuple(s for s in rec.transcript.segments if start <= s.start < end)
    spans = build_spans(frames, Transcript(rec.transcript.language, rec.transcript.source,
                                           rec.transcript.speech, segments),
                        max(_MIN_SPAN, (end - start) / _SPANS_PER_RENDER))
    header = (f"Timeline {fmt_time(start)}–{fmt_time(end)} of {fmt_time(rec.info.duration)} · "
              f"profile {rec.profile.name} · transcript {rec.transcript.source}/"
              f"{rec.transcript.speech}\n(frame numbers work with video_segment and video_frames)")
    if not spans:
        return f"{header}\n(nothing in this range)"
    out = header
    for index, span in enumerate(spans):
        block = _span_block(span)
        projected = len(out) + len(block) + 2
        reserve = _HINT_RESERVE if index + 1 < len(spans) else 0
        if projected + reserve > max_chars and (index > 0 or projected > max_chars):
            return f"{out}\n\n{_hint(span.start, end)}"[:max_chars]
        out += "\n\n" + block
    return out


def normalize_text(text: str) -> str:
    """Lowercase, strip accents and punctuation, collapse spaces (the form text is matched in)."""
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(c for c in decomposed if not unicodedata.combining(c))
    letters = "".join(c if unicodedata.category(c)[0] in "LNM" else " "
                      for c in stripped.casefold())
    return re.sub(r"\s+", " ", letters).strip()


def _fuzzy_hit(tokens: list[str], text: str) -> bool:
    words = text.split()
    return bool(words) and all(
        any(SequenceMatcher(None, tok, w).ratio() >= _FUZZY for w in words) for tok in tokens
    )


def search(rec: VideoRecord, query: str, max_results: int) -> list[SearchHit]:
    """Transcript matches for ``query``, in time order.

    Case- and accent-insensitive; every query word must start a word in the segment. If
    nothing matches exactly, near-matches (typos) are tried instead.
    """
    tokens = normalize_text(query).split()
    segs = sorted(rec.transcript.segments, key=lambda s: s.start)
    if not tokens or not segs:
        return []
    texts = [normalize_text(s.text) for s in segs]
    patterns = [re.compile(re.escape(tok) if UNSPACED.search(tok) else rf"\b{re.escape(tok)}")
                for tok in tokens]
    matches = [i for i, t in enumerate(texts) if all(p.search(t) for p in patterns)]
    if not matches and not any(UNSPACED.search(tok) for tok in tokens):
        matches = [i for i, t in enumerate(texts) if _fuzzy_hit(tokens, t)]
    hits: list[SearchHit] = []
    for i in matches[: max(0, max_results)]:
        neighbours = segs[max(0, i - 1) : i + 2]
        hits.append(SearchHit(segs[i].start, segs[i].end, _flat(segs[i].text),
                              " / ".join(_flat(s.text) for s in neighbours)))
    return hits
