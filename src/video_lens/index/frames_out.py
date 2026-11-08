"""Real frames at chosen moments, for answers: tiered widths and a byte budget."""
from __future__ import annotations

import logging
import shutil
import tempfile
from collections.abc import Sequence
from pathlib import Path

from PIL import UnidentifiedImageError

from video_lens.app import AppContext, source_path
from video_lens.errors import ExtractionFailed
from video_lens.frames import extract_frame
from video_lens.index.evidence import tier_widths
from video_lens.models import VideoRecord
from video_lens.render import encode_jpeg

__all__ = ["IMAGE_BUDGET", "moment_images"]

logger = logging.getLogger(__name__)

IMAGE_BUDGET = 5_000_000  # bytes of JPEG per tool result
_FRAME_BYTES = 1_200_000


def moment_images(app: AppContext, rec: VideoRecord, times: Sequence[float], width: int,
                  budget: int = IMAGE_BUDGET) -> list[bytes | None]:
    """A JPEG per time (``None`` where it could not be decoded or the budget ran out).

    The first two images use ``width``, the rest 55 % of it. Frames are decoded straight from
    the video into a private temporary folder, so parallel calls never share files.
    """
    source = source_path(rec)
    parent = app.store.video_dir(rec.video_id) / "ondemand"
    parent.mkdir(exist_ok=True)
    workdir = Path(tempfile.mkdtemp(prefix="find_", dir=parent))
    out: list[bytes | None] = []
    used = 0
    try:
        for index, (t, w) in enumerate(zip(times, tier_widths(len(times), width), strict=True)):
            path = workdir / f"m_{index}.jpg"
            try:
                extract_frame(source, max(0.0, float(t)), path, 0, app.settings)
                data = encode_jpeg(path, w, 80, _FRAME_BYTES)
            except (ExtractionFailed, OSError, UnidentifiedImageError):
                logger.warning("no frame for the index result at %.2fs", t)
                out.append(None)
                continue
            finally:
                path.unlink(missing_ok=True)
            if used + len(data) > budget:
                out.append(None)
                continue
            used += len(data)
            out.append(data)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    return out
