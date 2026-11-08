"""Atomic, self-healing files for the three index layers of one video."""
from __future__ import annotations

import json
import logging
import os
import threading
import zipfile
from pathlib import Path

import numpy as np

from video_lens.index.models import EmbedLayer, TextLayer, TextUnit

__all__ = ["IndexFiles"]

logger = logging.getLogger(__name__)

_TEXT_FILES = {"ocr": "ocr.json", "captions": "captions.json"}
_EMBED_FILE = "embed.npz"


def _tmp(path: Path) -> Path:
    return path.with_name(f"{path.name}.tmp-{os.getpid()}-{threading.get_ident()}")


class IndexFiles:
    """Reads and writes ``embed.npz``, ``ocr.json`` and ``captions.json`` in one directory.

    Writes go to a temporary file and are renamed into place, so a reader sees either the
    old layer or the new one. A file that cannot be read is deleted and reads as missing.
    """

    def __init__(self, directory: Path) -> None:
        self.directory = directory

    def _discard(self, path: Path) -> None:
        logger.warning("discarding unreadable index file %s", path)
        path.unlink(missing_ok=True)

    def save_embed(self, layer: EmbedLayer) -> None:
        """Write the embedding layer atomically."""
        self.directory.mkdir(parents=True, exist_ok=True)
        final = self.directory / _EMBED_FILE
        tmp = _tmp(final)
        try:
            with tmp.open("wb") as fh:
                np.savez(fh, times=layer.times.astype(np.float32),
                         vectors=layer.vectors.astype(np.float16),
                         embedder=np.array(layer.embedder), interval=np.array(layer.interval))
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, final)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    def load_embed(self) -> EmbedLayer | None:
        """The embedding layer, or ``None`` if absent or unreadable."""
        path = self.directory / _EMBED_FILE
        if not path.is_file():
            return None
        try:
            with np.load(path, allow_pickle=False) as data:
                return EmbedLayer(str(data["embedder"]), float(data["interval"]),
                                  data["times"].astype(np.float32), data["vectors"])
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
            self._discard(path)
            return None

    def save_text(self, kind: str, layer: TextLayer) -> None:
        """Write the ``ocr`` or ``captions`` layer atomically."""
        self.directory.mkdir(parents=True, exist_ok=True)
        final = self.directory / _TEXT_FILES[kind]
        tmp = _tmp(final)
        payload = {"backend": layer.backend,
                   "units": [[u.t, u.end, u.kind, u.text] for u in layer.units]}
        try:
            with tmp.open("w", encoding="utf-8") as fh:
                json.dump(payload, fh, ensure_ascii=False)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, final)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    def load_text(self, kind: str) -> TextLayer | None:
        """The ``ocr`` or ``captions`` layer, or ``None`` if absent or unreadable."""
        path = self.directory / _TEXT_FILES[kind]
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            units = tuple(TextUnit(float(t), float(e), str(k), str(x))
                          for t, e, k, x in data["units"])
            return TextLayer(str(data["backend"]), units)
        except (OSError, ValueError, KeyError, TypeError):
            self._discard(path)
            return None

    def status(self) -> dict[str, str | None]:
        """Backend name per layer (``embed``, ``ocr``, ``captions``); ``None`` if not built."""
        embed = self.load_embed()
        ocr, captions = self.load_text("ocr"), self.load_text("captions")
        return {"embed": embed.embedder if embed else None,
                "ocr": ocr.backend if ocr else None,
                "captions": captions.backend if captions else None}
