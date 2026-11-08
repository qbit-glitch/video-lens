"""MCP tools that read an ingested video: overview, segment, frames, transcript, search."""
from __future__ import annotations

import json
import logging
import shutil
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Literal

from mcp.server.mcpserver import Image, MCPServer
from mcp.types import ToolAnnotations
from pydantic import Field

from video_lens.app import AppContext, check_range, guarded, load_video, source_path, summary_text
from video_lens.errors import ExtractionFailed, InvalidArgument, NoVideoStream
from video_lens.frames import cap_evenly, extract_frame
from video_lens.index.evidence import load_units, screen_search
from video_lens.index.layers import IndexFiles
from video_lens.models import Frame, Segment, VideoRecord, Window
from video_lens.render import contact_sheets, encode_jpeg, frame_blocks
from video_lens.security import safe_lang, untrusted_block
from video_lens.timeline import fmt_time, outline, search

__all__ = ["overview_content", "register_read_tools"]

logger = logging.getLogger(__name__)

_CHAPTERS = 12
_PER_SHEET = 12
_SHEET_THUMB = 320
_SHEET_BYTES = 900_000
_SEGMENT_IMAGE_BUDGET = 4_000_000
_FRAMES_IMAGE_BUDGET = 6_000_000
_FRAME_BYTES = 1_200_000
_SEGMENT_TEXT_CHARS = 20_000  # transcript text per video_segment result
_ON_DEMAND_TARGET = 4  # a window with fewer recorded frames than this gets extra ones
_MIN_FRAME_GAP = 0.4  # on-demand frames closer than this to a recorded frame are skipped
_Format = Literal["text", "srt", "json"]
_Scope = Literal["speech", "screen", "all"]


def _window(rec: VideoRecord, start: float | None, end: float | None) -> tuple[float, float]:
    return Window(start, end).resolve(rec.info.duration)


def _in_window(segments: Sequence[Segment], win: tuple[float, float]) -> list[Segment]:
    return sorted((s for s in segments if s.end > win[0] and s.start < win[1]),
                  key=lambda s: s.start)


def _speech_note(rec: VideoRecord) -> str | None:
    """A one-line explanation when there is no transcript to show, else ``None``."""
    return {
        "none": "No speech was detected in this video.",
        "unknown": "Speech recognition was unavailable for this video (see its warnings).",
    }.get(rec.transcript.speech)


def _lines(segments: Sequence[Segment]) -> str:
    return "\n".join(f"[{fmt_time(s.start)}] {' '.join(s.text.split())}" for s in segments)


def _chapters_text(rec: VideoRecord) -> str:
    rows = []
    for number, chapter in enumerate(outline(rec, _CHAPTERS), start=1):
        idx = chapter.frame_indices
        frames = f"frames #{idx[0]}–#{idx[-1]}" if idx else "no frames"
        rows.append(f"{number}. {fmt_time(chapter.start)}–{fmt_time(chapter.end)} · {frames} · "
                    f"{chapter.opening}")
    return "outline (chapter openings are transcript text):\n" + untrusted_block(
        "outline", "\n".join(rows))


def _extra_frames(app: AppContext, rec: VideoRecord, win: tuple[float, float], have: list[Frame],
                  limit: int, width: int) -> tuple[list[Frame], Path | None]:
    """Frames extracted on demand when a window has too few recorded ones.

    They go into a private temporary folder (returned so the caller can delete it), so
    parallel calls for the same moment never touch each other's files.
    """
    want = min(limit, _ON_DEMAND_TARGET)
    missing = want - len(have)
    if missing <= 0 or not rec.info.has_video:
        return [], None
    source = source_path(rec)
    parent = app.store.video_dir(rec.video_id) / "ondemand"
    parent.mkdir(exist_ok=True)
    workdir = Path(tempfile.mkdtemp(prefix="seg_", dir=parent))
    taken = [f.t for f in have]
    extra: list[Frame] = []
    for i in range(missing):
        t = win[0] + (i + 0.5) * (win[1] - win[0]) / missing
        if any(abs(t - other) < _MIN_FRAME_GAP for other in taken):
            continue
        out = workdir / f"seg_{int(t * 1000)}.jpg"
        try:
            extract_frame(source, t, out, width, app.settings)
        except ExtractionFailed:
            logger.info("no on-demand frame at %.2fs", t)
            continue
        extra.append(Frame(-1, t, str(out), "on-demand", 0.0))
    return extra, workdir


def _interleave(win: tuple[float, float], frames: Sequence[Frame],
                blocks: Sequence[tuple[str, bytes]], segments: Sequence[Segment], omitted: int,
                rec: VideoRecord) -> list[str | Image]:
    """Frames and the speech between them, in time order, with transcript text capped."""
    ordered = sorted(segments, key=lambda s: s.start)
    content: list[str | Image] = [""]  # the header needs the final line count
    position = 0
    used = 0
    cut_at: float | None = None

    def flush(before: float | None) -> None:
        nonlocal position, used, cut_at
        lines: list[str] = []
        while cut_at is None and position < len(ordered):
            seg = ordered[position]
            if before is not None and seg.start >= before:
                break
            line = f"[{fmt_time(seg.start)}] {' '.join(seg.text.split())}"
            if used and used + len(line) + 1 > _SEGMENT_TEXT_CHARS:
                cut_at = seg.start
                break
            lines.append(line)
            used += len(line) + 1
            position += 1
        if lines:
            content.append(untrusted_block("transcript", "\n".join(lines)))

    for frame, (label, data) in zip(frames, blocks, strict=True):
        flush(frame.t)
        content += [label, Image(data=data, format="jpeg")]
    flush(None)
    content[0] = (f"Segment {fmt_time(win[0])}–{fmt_time(win[1])} of {fmt_time(rec.info.duration)} "
                  f"({len(blocks)} frame(s), {position} transcript line(s))")
    if not ordered:
        content.append(_speech_note(rec) or "(no speech in this window)")
    if cut_at is not None:
        content.append(f"[transcript truncated: {len(ordered) - position} more line(s) in this "
                       f"window; call again with start={int(cut_at)}]")
    if omitted:
        content.append(f"[{omitted} more frame(s) not shown: image budget reached or unreadable; "
                       "call again with a narrower window]")
    return content


def _srt_time(t: float) -> str:
    ms = round(t * 1000)
    hours, rest = divmod(ms, 3_600_000)
    minutes, rest = divmod(rest, 60_000)
    seconds, millis = divmod(rest, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def _units(fmt: _Format, segments: Sequence[Segment]) -> tuple[list[str], str]:
    """One text unit per segment for ``fmt`` and the separator that joins them."""
    if fmt == "srt":
        return ([f"{i}\n{_srt_time(s.start)} --> {_srt_time(s.end)}\n{' '.join(s.text.split())}\n"
                 for i, s in enumerate(segments, start=1)], "\n")
    if fmt == "json":
        return ([json.dumps({"start": s.start, "end": s.end, "text": s.text}, ensure_ascii=False)
                 for s in segments], ",\n")
    return ([f"[{fmt_time(s.start)}] {' '.join(s.text.split())}" for s in segments], "\n")


def _fit(units: list[str], sep: str, max_chars: int) -> tuple[list[str], int]:
    """The units that fit in ``max_chars`` (at least one) and how many were omitted."""
    kept: list[str] = []
    used = 0
    for unit in units:
        if kept and used + len(unit) + len(sep) > max_chars:
            break
        kept.append(unit)
        used += len(unit) + len(sep)
    return kept, len(units) - len(kept)


def overview_content(app: AppContext, video_id: str, max_sheets: int) -> list[str | Image]:
    """The overview text plus contact sheets for an ingested video (shared by two tools)."""
    check_range("max_sheets", max_sheets, 1, 6)
    rec = load_video(app, video_id)
    header = summary_text(rec).rsplit("\nnext:", 1)[0]
    content: list[str | Image] = [f"{header}\n{_chapters_text(rec)}"]
    if rec.frames:
        shown = cap_evenly(list(rec.frames), max_sheets * _PER_SHEET)
        sheets = contact_sheets(shown, _PER_SHEET, _SHEET_THUMB,
                                app.store.video_dir(video_id) / "sheets")
        content[0] = (f"{content[0]}\n{len(shown)} of {len(rec.frames)} frames are shown on "
                      f"{len(sheets)} contact sheet(s); each thumbnail reads '#number time'.")
        content += [Image(data=encode_jpeg(p, 1600, 80, _SHEET_BYTES), format="jpeg")
                    for p in sheets]
    return content


def register_read_tools(server: MCPServer, app: AppContext) -> None:
    """Register video_overview, video_segment, video_frames, video_transcript, video_search."""
    read_only = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True,
                                open_world_hint=False)

    @server.tool(annotations=read_only, structured_output=False)
    @guarded
    def video_overview(
        video_id: Annotated[str, Field(description="A video_id from video_ingest.")],
        max_sheets: Annotated[int, Field(description="Contact sheets to return (1-6).")] = 4,
    ) -> list[str | Image]:
        """Start here after ingesting: an outline of the whole video plus contact sheets.

        The outline lists chapters with time ranges, frame numbers and the first words spoken.
        Each contact sheet is a grid of frames whose labels read '#frame_number time', so you
        can see the whole video at a glance and then drill into any range with video_segment.
        """
        return overview_content(app, video_id, max_sheets)

    @server.tool(annotations=read_only, structured_output=False)
    @guarded
    def video_segment(
        video_id: Annotated[str, Field(description="A video_id from video_ingest.")],
        start: Annotated[float, Field(description="Start of the window in seconds.")],
        end: Annotated[float, Field(description="End of the window in seconds.")],
        max_frames: Annotated[int, Field(description="Most frames to return (1-24).")] = 12,
        width: Annotated[int, Field(description="Frame width in pixels (160-2048).")] = 1024,
    ) -> list[str | Image]:
        """Look at one stretch of the video: its frames interleaved with what was said.

        Returns labelled frames ('#number @time') and the transcript lines that fall between
        them, in time order. If the window holds few recorded frames, a few more are taken so
        you always get something to look at. Use video_frames to zoom into small text.
        """
        check_range("max_frames", max_frames, 1, 24)
        check_range("width", width, 160, 2048)
        rec = load_video(app, video_id)
        win = _window(rec, start, end)
        recorded = sorted((f for f in rec.frames if win[0] <= f.t <= win[1]), key=lambda f: f.t)
        extra, workdir = _extra_frames(app, rec, win, recorded, max_frames, width)
        try:
            chosen = cap_evenly(sorted([*recorded, *extra], key=lambda f: f.t), max_frames)
            packed = frame_blocks(chosen, width, _SEGMENT_IMAGE_BUDGET)
            segments = _in_window(rec.transcript.segments, win)
            return _interleave(win, packed.kept, packed.blocks, segments, packed.omitted, rec)
        finally:
            if workdir is not None:
                shutil.rmtree(workdir, ignore_errors=True)

    @server.tool(annotations=read_only, structured_output=False)
    @guarded
    def video_frames(
        video_id: Annotated[str, Field(description="A video_id from video_ingest.")],
        timestamps: Annotated[list[float], Field(description="Up to 12 times in seconds.")],
        width: Annotated[int, Field(description="Output width in pixels (64-4096).")] = 1280,
        crop: Annotated[list[float] | None, Field(
            description="Optional [x0, y0, x1, y1] fractions (0-1) to crop and enlarge, "
                        "for reading small text.")] = None,
    ) -> list[str | Image]:
        """Get exact frames at chosen times, optionally cropped and enlarged.

        Use this to read small on-screen text or inspect a detail: pass a crop box such as
        [0, 0.5, 0.5, 1] for the bottom-left quarter and a larger width. Frames come straight
        from the video, so any timestamp works, not just the recorded ones.
        """
        check_range("number of timestamps", len(timestamps), 1, 12)
        check_range("width", width, 64, 4096)
        if crop is not None and len(crop) != 4:
            raise InvalidArgument("crop needs exactly four numbers [x0, y0, x1, y1]",
                                  hint="Use fractions of the frame, for example [0, 0, 0.5, 0.5].")
        rec = load_video(app, video_id)
        if not rec.info.has_video:
            raise NoVideoStream("this is an audio-only recording, so it has no frames",
                                hint="Use video_transcript or video_search instead.")
        for t in timestamps:
            check_range("timestamp", float(t), 0.0, rec.info.duration)
        source = source_path(rec)
        parent = app.store.video_dir(video_id) / "ondemand"
        parent.mkdir(exist_ok=True)
        workdir = Path(tempfile.mkdtemp(prefix="frames_", dir=parent))  # private to this call
        box = (crop[0], crop[1], crop[2], crop[3]) if crop is not None else None
        content: list[str | Image] = []
        used = 0
        try:
            for index, t in enumerate(timestamps):
                out = workdir / f"f_{int(t * 1000)}.jpg"
                label = f"@{fmt_time(t)}.{int(t % 1 * 1000):03d}"
                try:
                    extract_frame(source, float(t), out, 0, app.settings)
                    data = encode_jpeg(out, width, 85, _FRAME_BYTES, box)
                except ExtractionFailed:
                    content.append(f"{label}: no frame could be decoded at this time")
                    continue
                finally:
                    out.unlink(missing_ok=True)
                if used + len(data) > _FRAMES_IMAGE_BUDGET:
                    content.append(f"[{len(timestamps) - index} frame(s) not shown: image budget "
                                   "reached; ask for fewer timestamps or a smaller width]")
                    break
                used += len(data)
                content += [label, Image(data=data, format="jpeg")]
        finally:
            shutil.rmtree(workdir, ignore_errors=True)
        return content

    @server.tool(annotations=read_only, structured_output=False)
    @guarded
    def video_transcript(
        video_id: Annotated[str, Field(description="A video_id from video_ingest.")],
        start: Annotated[float | None, Field(description="Window start in seconds.")] = None,
        end: Annotated[float | None, Field(description="Window end in seconds.")] = None,
        format: Annotated[_Format, Field(description="text, srt, or json.")] = "text",
        max_chars: Annotated[int, Field(description="Cap on the transcript size (20-200000); "
                                        "longer output ends with how to continue.")] = 20000,
    ) -> str:
        """The transcript, optionally for a time window, as text, SRT, or JSON.

        Says plainly when there is no speech or when speech recognition was unavailable.
        Long transcripts are cut at max_chars with the start time to continue from.
        """
        if format not in ("text", "srt", "json"):
            raise InvalidArgument(f"unknown format: {format!r}", hint="Use text, srt, or json.")
        check_range("max_chars", max_chars, 20, 200_000)
        rec = load_video(app, video_id)
        win = _window(rec, start, end)
        tr = rec.transcript
        head = (f"Transcript {fmt_time(win[0])}–{fmt_time(win[1])} · source {tr.source} · "
                f"language {safe_lang(tr.language) if tr.language else 'unknown'}")
        note = _speech_note(rec)
        segments = _in_window(tr.segments, win)
        if note or not segments:
            return f"{head}\n{note or '(no speech in this range)'}"
        units, sep = _units(format, segments)
        kept, omitted = _fit(units, sep, max_chars)
        body = sep.join(kept)
        if format == "json":
            body = f"[\n{body}\n]"
        text = f"{head}\n{untrusted_block('transcript', body)}"
        if omitted:
            resume = int(segments[len(kept)].start)
            text += f"\n[truncated: {omitted} more segment(s); call again with start={resume}]"
        return text

    @server.tool(annotations=read_only, structured_output=False)
    @guarded
    def video_search(
        video_id: Annotated[str, Field(description="A video_id from video_ingest.")],
        query: Annotated[str, Field(description="Words to find in the transcript.")],
        max_results: Annotated[int, Field(description="Most matches to return (1-50).")] = 10,
        scope: Annotated[_Scope, Field(
            description="speech (default): the transcript. screen: on-screen text and captions "
                        "from the index. all: all three.")] = "speech",
    ) -> str:
        """Find where something is said or shown: matches with timestamps.

        With the default scope this searches the transcript: matching ignores case and
        accents, needs every query word, and tolerates small typos. scope='screen' or 'all'
        also searches on-screen text and captions once video_index has built them. Pass a
        returned time to video_segment to see what was on screen then.
        """
        check_range("max_results", max_results, 1, 50)
        if not query.strip():
            raise InvalidArgument("query is empty", hint="Pass the words to look for.")
        if scope not in ("speech", "screen", "all"):
            raise InvalidArgument(f"unknown scope: {scope!r}", hint="Use speech, screen, or all.")
        rec = load_video(app, video_id)
        if scope != "speech":
            files = IndexFiles(app.store.video_dir(video_id) / "index")
            units = load_units(rec, files)
            return screen_search(units, query, scope, max_results,
                                 indexed=bool(units["ocr"] or units["caption"]))
        note = _speech_note(rec)
        if note:
            return note
        hits = search(rec, query, max_results)
        if not hits:
            return f"No matches for {query!r} in the transcript."
        rows = [f"[{fmt_time(h.start)}–{fmt_time(h.end)}] {h.text}\n    context: {h.context}"
                for h in hits]
        return f"{len(hits)} match(es):\n{untrusted_block('transcript', chr(10).join(rows))}"
