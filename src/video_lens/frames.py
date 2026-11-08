"""Choose which moments of a video to show Claude, and extract them as JPEGs.

Pipeline: scene-change times (ffmpeg) + a time floor + first/last + optional anchors,
extract each moment by seeking (robust for variable frame rate and rotation), drop
near-duplicates, then cap to the frame budget with even spacing.
"""
from __future__ import annotations

import logging
import math
import os
import shutil
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from video_lens.config import Settings
from video_lens.dedup import dedup_frames
from video_lens.errors import ExtractionFailed, NoVideoStream
from video_lens.models import Frame, SamplingParams, VideoInfo
from video_lens.proc import find_tool, run_cmd

__all__ = ["cap_evenly", "detect_scene_times", "extract_frame", "extract_frames", "plan_times"]

logger = logging.getLogger(__name__)

_SCENE_FPS = 8  # scene detection samples the video at this rate (0.125 s resolution)
_SCENE_WIDTH = 320  # and at this width, which is plenty for cut detection
_LAST_BACKOFF = 0.25  # the "last" frame is taken this far before the end
_MERGE_GAP = 0.2  # candidate moments closer than this are merged
_PRECAP_FACTOR = 4  # extract at most this many candidates per frame of budget
_POOL_CAP = 4
_RETRY_OFFSETS = {"last": (0.0, -0.2, -0.5)}
_SCAN_SPEED = 20.0  # assumed decode speed (x realtime) when sizing the scan timeout

Planned = tuple[float, str, float]  # (time, kind, score)


def detect_scene_times(video: Path, win: tuple[float, float], threshold: float,
                       settings: Settings) -> list[tuple[float, float]]:
    """Scene-change moments in ``win`` as ``(source_time_seconds, score)``, ascending."""
    start, end = win
    cmd = [find_tool("ffmpeg"), "-hide_banner", "-loglevel", "error"]
    if start > 0:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", str(video), "-t", f"{end - start:.3f}", "-an", "-sn", "-dn", "-vf",
            f"fps={_SCENE_FPS},scale={_SCENE_WIDTH}:-2,select='gt(scene,{threshold})',"
            "metadata=print:file=-", "-f", "null", "-"]
    timeout = max(float(settings.tool_timeout_s), (end - start) / _SCAN_SPEED)
    out = run_cmd(cmd, timeout=timeout).stdout
    cuts: list[tuple[float, float]] = []
    pending: float | None = None
    for line in out.splitlines():
        if "pts_time:" in line:
            try:
                pending = float(line.split("pts_time:", 1)[1].split()[0])
            except (ValueError, IndexError):
                pending = None
        elif "lavfi.scene_score=" in line and pending is not None:
            try:
                score = float(line.split("=", 1)[1])
            except ValueError:
                score = 0.0
            if start + pending > start:
                cuts.append((start + pending, min(max(score, 0.0), 1.0)))
            pending = None
    return sorted(cuts)


def _priority(item: Planned) -> tuple[int, float]:
    rank = {"first": 3, "last": 2}.get(item[1], 1)
    return (rank, item[2])


def _merge_close(items: list[Planned]) -> list[Planned]:
    merged: list[Planned] = []
    for item in items:
        if merged and item[0] - merged[-1][0] < _MERGE_GAP:
            if _priority(item) > _priority(merged[-1]):
                merged[-1] = item
            continue
        merged.append(item)
    return merged


def _fill_gaps(items: list[Planned], floor: float) -> list[Planned]:
    if floor <= 0:
        return items
    filled: list[Planned] = []
    for index, item in enumerate(items):
        filled.append(item)
        if index + 1 < len(items):
            gap = items[index + 1][0] - item[0]
            if gap > floor:
                extra = math.ceil(gap / floor) - 1
                filled += [(item[0] + gap * (i + 1) / (extra + 1), "floor", 0.1)
                           for i in range(extra)]
    return filled


def _precap(items: list[Planned], limit: int) -> list[Planned]:
    """Trim candidates to ``limit``: keep first/last, the strongest cuts, and even coverage."""
    if limit <= 0 or len(items) <= limit:
        return items
    keep = {0, len(items) - 1}
    inner = list(range(1, len(items) - 1))
    strongest = sorted(inner, key=lambda i: items[i][2], reverse=True)[: max(1, limit // 2)]
    keep.update(strongest)
    rest = [i for i in inner if i not in keep]
    keep.update(cap_evenly(rest, max(0, limit - len(keep))))
    return [items[i] for i in sorted(keep)]


def plan_times(scene: Sequence[tuple[float, float]], win: tuple[float, float],
               params: SamplingParams, anchors: Sequence[float] = ()) -> list[Planned]:
    """Moments to extract: ``(time, kind, score)`` ascending. Empty when the budget is 0."""
    if params.max_frames <= 0:
        return []
    start, end = win
    candidates: list[Planned] = [(start, "first", 1.0)]
    candidates += [(t, "scene", s) for t, s in scene if start < t < end]
    candidates += [(t, "anchor", 0.5) for t in anchors if start <= t <= end]
    last = max(start, end - _LAST_BACKOFF)
    if last > start:
        candidates.append((last, "last", 1.0))
    candidates.sort(key=lambda c: c[0])
    planned = _fill_gaps(_merge_close(candidates), params.floor_interval)
    return _precap(planned, params.max_frames * _PRECAP_FACTOR)


def cap_evenly[T](items: Sequence[T], n: int) -> list[T]:
    """Pick ``n`` evenly spaced items, always including the first and last."""
    if n <= 0 or not items:
        return []
    if n >= len(items):
        return list(items)
    if n == 1:
        return [items[0]]
    step = (len(items) - 1) / (n - 1)
    picked = sorted({round(i * step) for i in range(n)})
    return [items[i] for i in picked]


def _frame_filter(width: int) -> str:
    vf = "scale=trunc(iw*sar):ih,setsar=1"
    if width > 0:
        vf += f",scale='min({width},iw)':-2"
    return vf


def extract_frame(video: Path, t: float, out: Path, width: int, settings: Settings) -> None:
    """Write one JPEG of ``video`` at ``t`` s: upright, un-squeezed, at most ``width`` wide.

    A container's duration can exceed its last frame's timestamp, so a request in that final
    stretch finds no frame at or after ``t``. The frame shown at that moment is the last one,
    so it is returned instead of failing.
    """
    ffmpeg = find_tool("ffmpeg")
    vf = _frame_filter(width)
    head = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y"]
    out.unlink(missing_ok=True)
    try:
        run_cmd([*head, "-ss", f"{t:.3f}", "-i", str(video), "-frames:v", "1", "-vf", vf,
                 "-q:v", "3", str(out)], timeout=settings.tool_timeout_s)
    except ExtractionFailed:
        out.unlink(missing_ok=True)
    if not out.exists() or out.stat().st_size == 0:
        # Nothing at or after t: take the final frame (each frame overwrites the file).
        run_cmd([*head, "-sseof", "-1", "-i", str(video), "-vf", vf, "-update", "1",
                 "-q:v", "3", str(out)], timeout=settings.tool_timeout_s)
    if not out.exists() or out.stat().st_size == 0:
        raise ExtractionFailed(f"no frame could be decoded at {t:.2f}s")


def _stamp(t: float) -> str:
    return f"{int(t // 3600):02d}-{int(t % 3600 // 60):02d}-{t % 60:06.3f}"


def _extract_one(video: Path, item: Planned, index: int, cand_dir: Path, width: int,
                 settings: Settings) -> Frame | None:
    t, kind, score = item
    path = cand_dir / f"c{index:05d}.jpg"
    for offset in _RETRY_OFFSETS.get(kind, (0.0,)):
        moment = max(0.0, t + offset)
        try:
            extract_frame(video, moment, path, width, settings)
        except ExtractionFailed as exc:
            logger.warning("frame at %.2fs failed: %s", moment, exc)
            continue
        return Frame(index, moment, str(path), kind, score)
    return None


def extract_frames(video: Path, outdir: Path, info: VideoInfo, params: SamplingParams,
                   win: tuple[float, float], settings: Settings, anchors: Sequence[float] = (),
                   progress: Callable[[float], None] | None = None) -> list[Frame]:
    """Extract, de-duplicate and cap frames for ``win``; returns them in time order."""
    if not info.has_video:
        raise NoVideoStream("the input has no video stream",
                            hint="Audio-only files have no frames; use the transcript tools.")
    threshold = params.scene_threshold * (0.5 if params.adaptive else 1.0)
    scene = detect_scene_times(video, win, threshold, settings) if params.max_frames > 0 else []
    planned = plan_times(scene, win, params, anchors)
    if not planned:
        return []
    outdir.mkdir(parents=True, exist_ok=True)
    cand_dir = outdir / "_cand"
    shutil.rmtree(cand_dir, ignore_errors=True)
    cand_dir.mkdir()
    workers = min(_POOL_CAP, max(2, settings.workers * 2))
    found: list[Frame] = []
    try:
        pool = ThreadPoolExecutor(max_workers=workers)
        try:
            futures = [pool.submit(_extract_one, video, item, i, cand_dir, params.frame_width,
                                   settings) for i, item in enumerate(planned)]
            for done, future in enumerate(as_completed(futures), start=1):
                frame = future.result()
                if frame is not None:
                    found.append(frame)
                if progress is not None:
                    progress(done / len(futures))
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)  # cancelled/failed: drop queued frames
            raise
        pool.shutdown(wait=True)
        if not found:
            raise ExtractionFailed("could not extract any frame from the video",
                                   hint="The video may be corrupt or use an unsupported codec.")
        found.sort(key=lambda f: f.t)
        chosen = cap_evenly(dedup_frames(found, params.dedup_threshold), params.max_frames)
        final: list[Frame] = []
        for index, frame in enumerate(chosen):
            target = outdir / f"frame_{index:04d}_{_stamp(frame.t)}.jpg"
            os.replace(frame.path, target)
            final.append(Frame(index, frame.t, str(target), frame.kind, frame.score))
        return final
    finally:
        shutil.rmtree(cand_dir, ignore_errors=True)
