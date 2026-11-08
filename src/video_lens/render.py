"""Images for Claude: contact sheets, byte-budgeted JPEGs, crops, and labelled frame blocks."""
from __future__ import annotations

import io
import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, UnidentifiedImageError

from video_lens.errors import InvalidArgument
from video_lens.models import Frame
from video_lens.security import untrusted_block
from video_lens.timeline import fmt_time

__all__ = ["FrameBlocks", "contact_sheets", "encode_jpeg", "frame_blocks", "sheet_layout",
           "wrap_transcript_text"]

logger = logging.getLogger(__name__)

_MAX_COLS = 4
_GAP = 4
_QUALITY_LADDER = (70, 55, 40)
_MIN_WIDTH = 160
_SHRINK = 0.8
_MIN_PER_FRAME = 20_000


@dataclass(frozen=True)
class FrameBlocks:
    """Labelled JPEGs for a response, plus how many frames did not fit or could not be read."""

    blocks: tuple[tuple[str, bytes], ...]
    omitted: int
    kept: tuple[Frame, ...] = ()


def sheet_layout(n: int) -> tuple[int, int]:
    """``(columns, rows)`` of a near-square grid for ``n`` thumbnails, at most 4 columns."""
    cols = max(1, min(_MAX_COLS, math.ceil(math.sqrt(max(1, n)))))
    return cols, math.ceil(max(1, n) / cols)


def _font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.load_default(size=size)
    except (OSError, TypeError):
        return ImageFont.load_default()


def _thumb(path: str, cell: tuple[int, int], label: str, font_size: int) -> Image.Image:
    with Image.open(path) as src:
        img = src.convert("RGB")
    img.thumbnail(cell, Image.Resampling.LANCZOS)
    tile = Image.new("RGB", cell, (0, 0, 0))
    tile.paste(img, ((cell[0] - img.width) // 2, (cell[1] - img.height) // 2))
    draw = ImageDraw.Draw(tile)
    font = _font(font_size)
    box = draw.textbbox((2, 2), label, font=font)
    draw.rectangle((0, 0, box[2] + 3, box[3] + 3), fill=(0, 0, 0))
    draw.text((2, 2), label, fill=(255, 255, 255), font=font)
    return tile


def contact_sheets(frames: Sequence[Frame], per_sheet: int, thumb_width: int,
                   out_dir: Path) -> list[Path]:
    """Tile frames into labelled JPEG grids (``#index HH:MM:SS``) of ``per_sheet`` each."""
    if per_sheet < 1 or thumb_width < 16:
        raise InvalidArgument("per_sheet must be >= 1 and thumb_width >= 16")
    if not frames:
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    with Image.open(frames[0].path) as first:
        ratio = first.height / first.width
    cell = (thumb_width, max(16, round(thumb_width * ratio)))
    font_size = max(10, thumb_width // 14)
    paths: list[Path] = []
    for number, begin in enumerate(range(0, len(frames), per_sheet)):
        group = frames[begin : begin + per_sheet]
        cols, rows = sheet_layout(len(group))
        sheet = Image.new("RGB", (cols * cell[0] + (cols + 1) * _GAP,
                                  rows * cell[1] + (rows + 1) * _GAP), (24, 24, 24))
        for slot, frame in enumerate(group):
            try:
                tile = _thumb(frame.path, cell, f"#{frame.index} {fmt_time(frame.t)}", font_size)
            except (OSError, UnidentifiedImageError):
                logger.warning("skipping unreadable frame %s in contact sheet", frame.path)
                continue
            col, row = slot % cols, slot // cols
            sheet.paste(tile, (_GAP + col * (cell[0] + _GAP), _GAP + row * (cell[1] + _GAP)))
        path = out_dir / f"sheet_{number:02d}.jpg"
        sheet.save(path, "JPEG", quality=82)
        paths.append(path)
    return paths


def _save(img: Image.Image, quality: int) -> bytes:
    buffer = io.BytesIO()
    img.save(buffer, "JPEG", quality=quality, optimize=True)
    return buffer.getvalue()


def encode_jpeg(path: Path, width: int, quality: int, max_bytes: int,
                crop: tuple[float, float, float, float] | None = None) -> bytes:
    """JPEG bytes of ``path`` at most ``width`` wide and (when possible) ``max_bytes`` long.

    ``crop`` is a fractional ``(x0, y0, x1, y1)`` box; a cropped region may be enlarged to
    ``width`` so small text becomes legible. Quality drops first, then width, until it fits;
    if nothing fits the smallest attempt is returned.
    """
    with Image.open(path) as src:
        img = src.convert("RGB")
    if crop is not None:
        x0, y0, x1, y1 = crop
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise InvalidArgument(f"bad crop {crop}",
                                  hint="Use fractions with 0<=x0<x1<=1, same for y.")
        left, top = int(x0 * img.width), int(y0 * img.height)
        img = img.crop((left, top, max(left + 1, int(x1 * img.width)),
                        max(top + 1, int(y1 * img.height))))
        target = width
    else:
        target = min(width, img.width)
    target = max(_MIN_WIDTH if crop is None and img.width >= _MIN_WIDTH else 1, target)
    data = b""
    while True:
        resized = img.resize((target, max(1, round(img.height * target / img.width))),
                             Image.Resampling.LANCZOS)
        for q in (quality, *_QUALITY_LADDER):
            data = _save(resized, q)
            if len(data) <= max_bytes:
                return data
        if target <= _MIN_WIDTH:
            return data
        target = max(_MIN_WIDTH, int(target * _SHRINK))


def frame_blocks(frames: Sequence[Frame], width: int, budget_bytes: int) -> FrameBlocks:
    """Encode frames in order until ``budget_bytes`` of images is reached.

    Unreadable frames and frames beyond the budget are counted in ``omitted``.
    """
    per_frame = max(_MIN_PER_FRAME, budget_bytes // max(1, len(frames)))
    blocks: list[tuple[str, bytes]] = []
    kept: list[Frame] = []
    used = 0
    omitted = 0
    for position, frame in enumerate(frames):
        try:
            data = encode_jpeg(Path(frame.path), width, 80, per_frame)
        except (OSError, UnidentifiedImageError):
            logger.warning("frame %s could not be read", frame.path)
            omitted += 1
            continue
        if used + len(data) > budget_bytes:
            omitted += len(frames) - position
            break
        used += len(data)
        number = f"#{frame.index} " if frame.index >= 0 else ""
        blocks.append((f"{number}@{fmt_time(frame.t)} ({frame.kind})", data))
        kept.append(frame)
    return FrameBlocks(tuple(blocks), omitted, tuple(kept))


def wrap_transcript_text(text: str) -> str:
    """Fence transcript text as untrusted video content."""
    return untrusted_block("transcript", text)
