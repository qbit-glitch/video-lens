"""Dense, small frames for the embedding index: one streaming ffmpeg pass, no files on disk."""
from __future__ import annotations

import logging
import subprocess  # noqa: S404
import tempfile
import threading
from collections.abc import Callable, Iterator, Sequence

import numpy as np
from PIL import Image, UnidentifiedImageError

from video_lens.config import Settings
from video_lens.errors import ExtractionFailed, ToolTimeout
from video_lens.index.embed_base import INPUT_SIZE
from video_lens.models import Frame
from video_lens.proc import find_tool

__all__ = ["iter_batches", "load_frame_files", "plan_interval"]

logger = logging.getLogger(__name__)

_FRAME_BYTES = INPUT_SIZE * INPUT_SIZE * 3
_SCAN_SPEED = 20.0  # assumed decode speed (x realtime) when sizing the timeout
_STDERR_TAIL = 1000


def plan_interval(duration: float, max_frames: int, min_interval: float = 0.5) -> float:
    """Seconds between dense samples: at most ``max_frames`` samples, never denser than 2 fps."""
    return max(min_interval, duration / max_frames)


def _command(video: str, win: tuple[float, float], interval: float) -> list[str]:
    start, end = win
    vf = (f"fps=1/{interval:.6f},scale=trunc(iw*sar):ih,setsar=1,"
          f"scale={INPUT_SIZE}:{INPUT_SIZE}:flags=bicubic")
    cmd = [find_tool("ffmpeg"), "-hide_banner", "-loglevel", "error"]
    if start > 0:
        cmd += ["-ss", f"{start:.3f}"]
    return [*cmd, "-i", video, "-t", f"{end - start:.3f}", "-an", "-sn", "-dn", "-vf", vf,
            "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]


def iter_batches(video: object, win: tuple[float, float], interval: float, batch: int,
                 settings: Settings, cancelled: Callable[[], bool] | None = None,
                 ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield ``(times, frames)`` batches: float32 source-clock seconds and uint8 RGB frames.

    One ffmpeg process decodes ``win`` at one frame per ``interval`` seconds, squashed to
    224x224 the way the embedder expects. Stops (and kills ffmpeg) when ``cancelled()`` is true.
    """
    argv = _command(str(video), win, interval)
    timeout = max(float(settings.tool_timeout_s), (win[1] - win[0]) / _SCAN_SPEED)
    # stderr goes to a file: a corrupt video makes ffmpeg write far more than a pipe buffer
    # holds, and an unread full pipe would stall ffmpeg and this reader until the timeout.
    err_file = tempfile.TemporaryFile()  # noqa: SIM115 - closed in the finally block below
    proc = subprocess.Popen(  # noqa: S603
        argv, stdout=subprocess.PIPE, stderr=err_file, stdin=subprocess.DEVNULL, shell=False)
    timed_out = threading.Event()

    def _kill() -> None:
        timed_out.set()
        proc.kill()

    watchdog = threading.Timer(timeout, _kill)
    watchdog.start()
    produced = 0
    try:
        stdout = proc.stdout
        if stdout is None:  # pragma: no cover - Popen(stdout=PIPE) always sets it
            raise ExtractionFailed("ffmpeg gave no output stream")
        while True:
            raw = stdout.read(_FRAME_BYTES * batch)
            count = len(raw) // _FRAME_BYTES
            if count == 0:
                break
            frames = np.frombuffer(raw[: count * _FRAME_BYTES], dtype=np.uint8).reshape(
                count, INPUT_SIZE, INPUT_SIZE, 3)
            times = (win[0] + (produced + np.arange(count)) * interval).astype(np.float32)
            produced += count
            yield times, frames
            if cancelled is not None and cancelled():
                return
    finally:
        watchdog.cancel()
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        err_file.seek(0, 2)
        err_file.seek(max(0, err_file.tell() - _STDERR_TAIL))
        stderr = err_file.read().decode(errors="replace")
        err_file.close()
        if proc.stdout is not None:
            proc.stdout.close()
    if timed_out.is_set():
        raise ToolTimeout(f"ffmpeg timed out after {timeout:.0f}s while sampling frames",
                          hint="Raise VIDEO_LENS_TOOL_TIMEOUT_S or index a shorter window.")
    if produced == 0 and proc.returncode not in (0, None):
        raise ExtractionFailed(f"ffmpeg could not sample frames: {stderr.strip()[-_STDERR_TAIL:]}")


def load_frame_files(frames: Sequence[Frame]) -> tuple[np.ndarray, np.ndarray]:
    """Times and 224x224 RGB arrays for recorded frame JPEGs; unreadable files are skipped."""
    times: list[float] = []
    arrays: list[np.ndarray] = []
    for frame in frames:
        try:
            with Image.open(frame.path) as src:
                small = src.convert("RGB").resize((INPUT_SIZE, INPUT_SIZE),
                                                  Image.Resampling.BICUBIC)
        except (OSError, UnidentifiedImageError):
            logger.warning("skipping unreadable frame %s for the index", frame.path)
            continue
        times.append(frame.t)
        arrays.append(np.asarray(small, dtype=np.uint8))
    if not arrays:
        return np.zeros(0, np.float32), np.zeros((0, INPUT_SIZE, INPUT_SIZE, 3), np.uint8)
    return np.asarray(times, dtype=np.float32), np.stack(arrays)
