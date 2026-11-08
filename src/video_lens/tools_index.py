"""MCP tools for the retrieval layer: video_index, video_find, video_evidence."""
from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Annotated

from mcp.server.mcpserver import Image, MCPServer
from mcp.types import ToolAnnotations
from pydantic import Field

from video_lens.app import AppContext, check_range, guarded, job_result, load_video
from video_lens.errors import InvalidArgument, NotFound, NoVideoStream, VideoLensError
from video_lens.index.build import index_dir, missing_layers, status_text, submit_index
from video_lens.index.evidence import KINDS, load_units, render_snippets, snippets
from video_lens.index.frames_out import moment_images
from video_lens.index.fuse import fuse, route
from video_lens.index.layers import IndexFiles
from video_lens.index.models import EmbedLayer, Moment, TextUnit
from video_lens.index.retrieve import (
    default_gap,
    embedder_understands,
    layer_span,
    search_visual,
)
from video_lens.index.text_rank import rank_units
from video_lens.models import VideoRecord, Window
from video_lens.timeline import fmt_time

__all__ = ["register_index_tools"]

logger = logging.getLogger(__name__)

_MAX_WAIT = 55.0
_MAX_OPTIONS = 10
_LAYER_SETS = {"embed": ["embed"], "text": ["ocr", "captions"],
               "full": ["embed", "ocr", "captions"]}
_TEXT_HITS = 8


def _stamp(t: float) -> str:
    return f"{fmt_time(t)}.{int(t % 1 * 1000):03d}"


def _options(options: Sequence[str] | None) -> list[str]:
    cleaned = [o for o in (options or []) if isinstance(o, str)]
    if len(options or []) > _MAX_OPTIONS or len(cleaned) != len(options or []) or any(
            not o.strip() for o in cleaned):
        raise InvalidArgument(f"options must be at most {_MAX_OPTIONS} non-empty strings",
                              hint="Pass the answer choices as a short list of text.")
    return cleaned


def _ready(app: AppContext, rec: VideoRecord, layers: list[str],
           wait: float) -> tuple[bool, str]:
    """Make sure ``layers`` exist; ``(True, status)`` when they do, else ``(False, progress)``.

    Layers that are already built never start a job (and so never queue behind a long build
    of another layer); missing ones are built by a job shared per video.
    """
    files = IndexFiles(index_dir(app, rec.video_id))
    if not missing_layers(app, rec, files, layers):
        return True, status_text(files, rec.options_fp)
    job = submit_index(app, rec.video_id, layers)
    done = app.jobs.wait(job.id, wait)
    text = job_result(done)  # raises the coded error when the job failed
    return done.state == "done", text


def _start_ocr(app: AppContext, rec: VideoRecord, files: IndexFiles) -> bool:
    """Start building the OCR layer in the background (never waited on); True if one is
    running or was just started. Needs no embedder, so it works for text-only answers too."""
    if not rec.frames or files.load_text("ocr", rec.options_fp) is not None:
        return False
    if app.index.resolve_ocr() is None:
        return False
    submit_index(app, rec.video_id, ["ocr"])
    return True


def _label(prefix: str, m: Moment, extra: str = "") -> str:
    letter = chr(65 + m.option) if m.option is not None and m.option < 26 else None
    option = f" · favors option {letter}" if letter else ""
    return f"{prefix} @{_stamp(m.t)} {extra}{option}".rstrip()


def _frame_line(index: int, m: Moment) -> str:
    sources = "+".join(m.sources)
    return _label(f"frame {index}", m, f"({sources})")


def _find_content(app: AppContext, rec: VideoRecord, files: IndexFiles, layer: EmbedLayer,
                  moments: list[Moment], width: int, status: str) -> list[str | Image]:
    if not moments:
        return ["No frames fall in that window."]
    units = load_units(rec, files)
    radius = max(3.0, 2 * layer.interval)
    datas = moment_images(app, rec, [m.t for m in moments], width)
    content: list[str | Image] = [
        f"{len(moments)} moment(s) most similar to the query, best first. Scores are cosine "
        f"similarities: compare them within this list, not across searches.\n{status}"]
    for rank, (moment, data) in enumerate(zip(moments, datas, strict=True), start=1):
        head = _label(f"#{rank}", moment, f"score {moment.score:.3f}")
        notes = render_snippets(snippets(units, moment.t, radius))
        content.append(head + (f"\n{notes}" if notes else "") +
                       ("" if data is not None else "\n(no frame could be decoded here)"))
        if data is not None:
            content.append(Image(data=data, format="jpeg"))
    content.append("next: video_segment(video_id, start, end) around a moment for the speech and "
                   "frames before and after it; video_frames to zoom into small text.")
    return content


def _evidence_content(app: AppContext, rec: VideoRecord, files: IndexFiles,
                      units: dict[str, list[TextUnit]], layer: EmbedLayer | None,
                      fused: list[Moment], shown: list[Moment], kind: str, notes: list[str],
                      status: str, width: int) -> list[str | Image]:
    radius = max(3.0, 2 * (layer.interval if layer else 1.0))
    head = [f"Evidence for the question (route: {kind}, {len(shown)} frame(s) shown). {status}",
            *notes]
    content: list[str | Image] = ["\n".join(head)]
    datas = moment_images(app, rec, [m.t for m in shown], width) if shown else []
    for number, (moment, data) in enumerate(zip(shown, datas, strict=True), start=1):
        text = render_snippets(snippets(units, moment.t, radius))
        content.append(_frame_line(number, moment) + (f"\n{text}" if text else "") +
                       ("" if data is not None else "\n(no frame could be decoded here)"))
        if data is not None:
            content.append(Image(data=data, format="jpeg"))
    shown_times = {m.t for m in shown}
    rest = [m for m in fused if m.t not in shown_times]
    if rest:
        rows = []
        for moment in rest:
            text = render_snippets(snippets(units, moment.t, radius))
            rows.append(f"- @{_stamp(moment.t)} ({'+'.join(moment.sources)})" +
                        (f"\n{text}" if text else ""))
        content.append("Other candidate moments:\n" + "\n".join(rows))
    best = (shown or fused)[0]
    start = max(0, int(best.t) - 5)
    content.append(f'next: video_segment(video_id="{rec.video_id}", start={start}, '
                   f"end={start + 10}) shows the best moment with its speech; video_frames can "
                   "zoom into small text. Answer from the frames, not from the text alone.")
    return content


def register_index_tools(server: MCPServer, app: AppContext) -> None:
    """Register video_index, video_find and video_evidence."""
    read_only = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True,
                                open_world_hint=False)
    writes_cache = ToolAnnotations(title="Build a video's search index", read_only_hint=False,
                                   destructive_hint=False, idempotent_hint=True,
                                   open_world_hint=False)

    @server.tool(annotations=writes_cache)
    @guarded
    def video_index(
        video_id: Annotated[str, Field(description="A video_id from video_ingest or video_watch.")],
        layers: Annotated[str, Field(description="embed (visual search, fast), text (on-screen "
                                     "text and captions) or full (all three).")] = "embed",
        wait_seconds: Annotated[float, Field(description="How long to wait before returning a "
                                             "job id (0-55).")] = 45.0,
    ) -> str:
        """Build the search index for a video so video_find, video_evidence and video_search
        (scope screen) work. They build what they need on first use; call this to prepare ahead
        or to opt into captions ('full'), which take minutes and need a local vision model.

        Returns which layers exist (embed = visual search, ocr = on-screen text, captions), or
        a job_id to poll with video_status when it takes longer than wait_seconds.
        """
        wait = check_range("wait_seconds", float(wait_seconds), 0.0, _MAX_WAIT)
        if layers not in _LAYER_SETS:
            raise InvalidArgument(f"unknown layers: {layers!r}", hint="Use embed, text, or full.")
        rec = load_video(app, video_id)
        return _ready(app, rec, _LAYER_SETS[layers], wait)[1]

    @server.tool(annotations=read_only, structured_output=False)
    @guarded
    def video_find(
        video_id: Annotated[str, Field(description="A video_id from video_ingest or video_watch.")],
        query: Annotated[str, Field(description="What to look for, described as you would "
                                    "caption it: 'a whiteboard with a graph', 'the red car'.")],
        options: Annotated[list[str] | None, Field(
            description="Optional answer choices (at most 10). Each is scored together with the "
                        "query and the result says which option a frame favors.")] = None,
        max_results: Annotated[int, Field(description="Most moments to return (1-12).")] = 6,
        width: Annotated[int, Field(description="Width of the best two frames in pixels "
                                    "(160-2048); the others are smaller.")] = 768,
        window_start: Annotated[float | None, Field(description="Only search from this "
                                                    "second.")] = None,
        window_end: Annotated[float | None, Field(description="Only search up to this "
                                                  "second.")] = None,
        wait_seconds: Annotated[float, Field(description="How long to wait for the index to be "
                                             "built (0-55).")] = 45.0,
    ) -> list[str | Image]:
        """Search the video's pictures: the moments that look most like a text description.

        Ranks frames by visual similarity to the query (a local image-text model) and returns
        the best moments as real frames with their times, plus any speech, on-screen text or
        captions near them. The first call for a video builds an index (seconds to a minute;
        you may get a job_id to poll with video_status). Use it when you know what you are
        looking for but not when it happens; use video_search for spoken words.
        """
        check_range("max_results", max_results, 1, 12)
        check_range("width", width, 160, 2048)
        wait = check_range("wait_seconds", float(wait_seconds), 0.0, _MAX_WAIT)
        if not query.strip():
            raise InvalidArgument("query is empty", hint="Describe what to look for.")
        choices = _options(options)
        if window_start is not None and window_end is not None and window_start >= window_end:
            raise InvalidArgument("window_start must be before window_end",
                                  hint="Use seconds, for example window_start=60 window_end=120.")
        rec = load_video(app, video_id)
        if not rec.info.has_video:
            raise NoVideoStream("this is an audio-only recording, so it has no frames to search",
                                hint="Use video_search or video_transcript instead.")
        done, status = _ready(app, rec, ["embed"], wait)
        if not done:
            return [status]
        files = IndexFiles(index_dir(app, video_id))
        layer = files.load_embed(rec.options_fp)
        if layer is None:
            raise NotFound("the index disappeared (the cache may have been cleared)",
                           hint="Call video_find again to rebuild it.")
        embedder = app.index.resolve_embedder(app.settings)
        if not embedder_understands(embedder, [query, *choices]):
            raise InvalidArgument("the image-text model cannot read this text (its vocabulary "
                                  "is English-centric), so every query would rank the same",
                                  hint="Describe what to look for in English.")
        window = (Window(window_start, window_end).resolve(rec.info.duration)
                  if window_start is not None or window_end is not None else None)
        span = (window[1] - window[0]) if window else layer_span(layer)
        moments = search_visual(layer, embedder, query, choices, max_results,
                                default_gap(span, max_results, layer.interval), window)
        return _find_content(app, rec, files, layer, moments, width, status)

    @server.tool(annotations=read_only, structured_output=False)
    @guarded
    def video_evidence(
        video_id: Annotated[str, Field(description="A video_id from video_ingest or video_watch.")],
        question: Annotated[str, Field(description="The question to answer about the video.")],
        options: Annotated[list[str] | None, Field(
            description="Optional answer choices (at most 10) for a multiple-choice "
                        "question.")] = None,
        budget: Annotated[str, Field(description="low, normal or high: how many frames to "
                                     "return (3, 6 or 10).")] = "normal",
        wait_seconds: Annotated[float, Field(description="How long to wait for the index to be "
                                             "built (0-55).")] = 45.0,
    ) -> list[str | Image]:
        """One call to gather the evidence for a question: the moments most likely to answer it.

        Combines what was said, on-screen text, captions (if built) and visual similarity to
        the question, then returns the best moments with their nearby text and real frames.
        Questions about what was said get fewer frames; questions about order or counting get
        frames in time order. Look at the frames before answering, and use video_segment or
        video_frames on a moment for more. Visual search is skipped, with a note, if its model
        is not installed.
        """
        wait = check_range("wait_seconds", float(wait_seconds), 0.0, _MAX_WAIT)
        if not question.strip():
            raise InvalidArgument("question is empty", hint="Pass the question to answer.")
        choices = _options(options)
        rec = load_video(app, video_id)
        files = IndexFiles(index_dir(app, video_id))
        notes: list[str] = []
        status = ""
        unavailable: VideoLensError | None = None
        if rec.info.has_video:
            try:
                done, status = _ready(app, rec, ["embed"], wait)
            except VideoLensError as exc:
                if exc.code != "index_unavailable":
                    raise
                unavailable = exc
                notes.append(f"note: visual search is unavailable ({exc.message}). {exc.hint} "
                             "Showing text matches only; use video_segment at these times to look.")
            else:
                if not done:
                    return [status]
            if _start_ocr(app, rec, files):
                notes.append("note: on-screen text is being indexed in the background; ask "
                             "again in a moment to include it.")
        layer = (files.load_embed(rec.options_fp)
                 if rec.info.has_video and unavailable is None else None)
        units = load_units(rec, files)
        if layer is not None and not embedder_understands(
                app.index.resolve_embedder(app.settings), [question, *choices]):
            notes.append("note: the image-text model cannot read this text (its vocabulary is "
                         "English-centric), so visual search was skipped; rephrase in English "
                         "to add visual matches.")
            layer = None
        if layer is None and not any(units.values()):
            if unavailable is not None:
                raise unavailable
            return ["Nothing to search: this video has no speech, no on-screen text and no "
                    "frames that could be indexed."]
        plan = route(question, rec.transcript.speech == "present", budget)
        query_text = " ".join([question, *choices])
        text_hits = {kind: rank_units(units[kind], query_text, _TEXT_HITS)
                     for kind in KINDS if units[kind]}
        visual: list[Moment] = []
        if layer is not None:
            gap = default_gap(layer_span(layer), 2 * plan.images, layer.interval)
            visual = search_visual(layer, app.index.resolve_embedder(app.settings), question,
                                   choices, max(2 * plan.images, 6), gap)
        merge_gap = max(2 * (layer.interval if layer else 1.0), 3.0)
        fused = fuse(visual, text_hits, merge_gap, k=max(2 * plan.images, _TEXT_HITS))
        if not fused:
            return [f"No evidence found for this question. {status}\n"
                    f"next: video_overview(video_id=\"{video_id}\") for the outline."]
        shown = fused[:plan.images] if layer is not None else []
        if plan.kind == "temporal":
            shown = sorted(shown, key=lambda m: m.t)
        return _evidence_content(app, rec, files, units, layer, fused, shown, plan.kind, notes,
                                 status, 768)
