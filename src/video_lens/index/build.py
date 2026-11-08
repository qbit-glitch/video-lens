"""Build the per-video index layers on demand, under a lock, as a cancellable job."""
from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from video_lens.app import AppContext, load_video, source_path
from video_lens.errors import ExtractionFailed, InvalidArgument, NoVideoStream
from video_lens.index.caption_layer import build_caption_layer
from video_lens.index.layers import IndexFiles
from video_lens.index.models import EmbedLayer
from video_lens.index.ocr_layer import build_ocr_layer
from video_lens.index.sampler import iter_batches, load_frame_files, plan_interval
from video_lens.jobs import Job, ProgressReporter
from video_lens.models import VideoRecord

__all__ = ["LAYERS", "build_embed_layer", "ensure_layers", "index_dir", "missing_layers",
           "status_text", "submit_index"]

logger = logging.getLogger(__name__)

LAYERS = ("embed", "ocr", "captions")
_BATCH = 32


def index_dir(app: AppContext, video_id: str) -> Path:
    """Where a video's index files live."""
    return app.store.path_for(video_id) / "index"  # never recreates an evicted video


def build_embed_layer(app: AppContext, rec: VideoRecord, progress: ProgressReporter) -> EmbedLayer:
    """Embed a dense uniform pass over the ingested window plus the recorded frames, and save it.

    Times are on the source video's clock. Raises ``NoVideoStream`` for audio-only media and
    ``NotFound`` when the media file is gone; ``JobCancelled`` leaves nothing saved.
    """
    if not rec.info.has_video:
        raise NoVideoStream("this is an audio-only recording, so it has no frames to index",
                            hint="Use video_search or video_transcript instead.")
    embedder = app.index.resolve_embedder(app.settings)
    source = source_path(rec)
    duration = rec.info.duration
    stored = app.store.load_window(rec.video_id) or (0.0, duration)
    win = (max(0.0, stored[0]), min(duration, stored[1]))
    interval = plan_interval(win[1] - win[0], app.settings.index_max_frames)
    progress.stage("indexing", 0.05)
    app.store.touch(rec.video_id)
    times: list[np.ndarray] = []
    vectors: list[np.ndarray] = []
    span = max(1e-6, win[1] - win[0])
    for batch_times, frames in iter_batches(source, win, interval, _BATCH, app.settings,
                                            progress.cancelled):
        times.append(batch_times)
        vectors.append(embedder.embed_images(frames))
        app.store.touch(rec.video_id)  # a long build must not make this video the LRU victim
        progress.stage("indexing", 0.05 + 0.8 * min(1.0, (float(batch_times[-1]) - win[0]) / span))
    kept_times, kept_frames = load_frame_files(rec.frames)
    if len(kept_times):
        times.append(kept_times)
        vectors.append(embedder.embed_images(kept_frames))
    if not times:
        raise ExtractionFailed("no frames could be sampled for the index",
                               hint="The video may be corrupt or use an unsupported codec.")
    all_times = np.concatenate(times).astype(np.float32)
    order = np.argsort(all_times, kind="stable")
    layer = EmbedLayer(embedder.name, interval, all_times[order],
                       np.concatenate(vectors)[order].astype(np.float16), rec.options_fp)
    progress.stage("saving", 0.95)
    IndexFiles(index_dir(app, rec.video_id)).save_embed(layer)
    return layer


def status_text(files: IndexFiles, expect: str | None = None) -> str:
    """One paragraph: which layers exist (``✓``) and which do not (``✗``)."""
    embed = files.load_embed(expect)
    ocr, captions = files.load_text("ocr", expect), files.load_text("captions", expect)
    parts = [f"embed ✓ ({len(embed.times)} frames, about every {embed.interval:.1f} s)"
             if embed else "embed ✗",
             f"ocr ✓ ({len(ocr.units)} text snippets)" if ocr else "ocr ✗",
             f"captions ✓ ({len(captions.units)})" if captions else "captions ✗"]
    return "index: " + " · ".join(parts)


def missing_layers(app: AppContext, rec: VideoRecord, files: IndexFiles,
                   layers: Sequence[str]) -> list[str]:
    """The requested layers that are absent, built from another ingest, or (for ``embed``)
    built by a different embedder. Raises ``IndexUnavailable`` if ``embed`` is asked for and
    no embedder can run."""
    missing: list[str] = []
    if "embed" in layers:
        current = files.load_embed(rec.options_fp)
        if current is None or current.embedder != app.index.resolve_embedder(app.settings).name:
            missing.append("embed")
    for kind in ("ocr", "captions"):
        if kind in layers and files.load_text(kind, rec.options_fp) is None:
            missing.append(kind)
    return missing


def ensure_layers(app: AppContext, video_id: str, layers: Sequence[str],
                  progress: ProgressReporter) -> str:
    """Build any of ``layers`` that is missing (under the video's index lock); return a status.

    A cached embedding layer from a different embedder is rebuilt, because its vectors would
    not be comparable with new query vectors.
    """
    for layer in layers:
        if layer not in LAYERS:
            raise InvalidArgument(f"unknown index layer: {layer!r}",
                                  hint="Use: " + ", ".join(LAYERS) + ".")
    started = time.monotonic()
    warnings: list[str] = []
    with app.store.lock(video_id, "index"):
        rec = load_video(app, video_id)
        files = IndexFiles(index_dir(app, video_id))
        missing = missing_layers(app, rec, files, layers)
        if "embed" in missing:
            build_embed_layer(app, rec, progress)
        if "ocr" in missing:
            _build_ocr(app, rec, files, progress, warnings)
        explicit = "captions" in layers
        wants_captions = explicit or app.settings.captions_auto
        if wants_captions and files.load_text("captions", rec.options_fp) is None:
            _build_captions(app, rec, files, progress, warnings, explicit)
        progress.stage("done", 1.0)
        logger.info("index layers %s ready for %s in %.1fs", list(layers), video_id,
                    time.monotonic() - started)
        return "\n".join([status_text(files, rec.options_fp), *warnings])


def _build_ocr(app: AppContext, rec: VideoRecord, files: IndexFiles, progress: ProgressReporter,
               warnings: list[str]) -> None:
    engine = app.index.resolve_ocr()
    if engine is None:
        warnings.append("note: no OCR engine is available, so on-screen text is not indexed "
                        "(macOS: uv sync --extra ocr)")
    elif not rec.frames:
        warnings.append("note: this video has no frames, so there is no on-screen text to read")
    else:
        files.save_text("ocr", build_ocr_layer(app, rec, engine, progress))


def submit_index(app: AppContext, video_id: str, layers: Sequence[str]) -> Job:
    """Run :func:`ensure_layers` as a background job (one active job per video and layer set)."""
    wanted = list(layers)
    key = f"index:{video_id}:{'+'.join(wanted)}"
    return app.jobs.submit(key, lambda progress: ensure_layers(app, video_id, wanted, progress))


def _build_captions(app: AppContext, rec: VideoRecord, files: IndexFiles,
                    progress: ProgressReporter, warnings: list[str], explicit: bool) -> None:
    captioner = app.index.resolve_captioner(app.settings)
    if captioner is None:
        if explicit:
            warnings.append("note: no captioning model is available, so captions were not built "
                            "(macOS: uv sync --extra captions, then "
                            "video-lens-mcp --fetch-captions)")
    elif not rec.frames:
        if explicit:
            warnings.append("note: this video has no frames to caption")
    else:
        files.save_text("captions", build_caption_layer(app, rec, captioner, progress))
