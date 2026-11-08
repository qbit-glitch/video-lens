"""Atomic, self-healing files for the three index layers of one video."""
from __future__ import annotations

import json
import logging
import os
import threading
import zipfile
from pathlib import Path

import numpy as np

from video_lens.errors import NotFound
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
    Every layer remembers the ingest (``options_fp``) it was built from; a reader that passes
    ``expect`` gets ``None`` for a layer from a different ingest, because its times and
    frames no longer describe the video as it is cached now.
    """

    def __init__(self, directory: Path) -> None:
        self.directory = directory

    def _discard(self, path: Path) -> None:
        logger.warning("discarding unreadable index file %s", path)
        path.unlink(missing_ok=True)

    def _prepare(self) -> None:
        """Create the index folder, but never the video folder above it: if the video was
        evicted or deleted while a build ran, the build must fail, not resurrect the entry."""
        if not self.directory.parent.is_dir():
            raise NotFound("the video was removed from the cache while it was being indexed",
                           hint="Run video_ingest again, then repeat the request.")
        self.directory.mkdir(exist_ok=True)

    def save_embed(self, layer: EmbedLayer) -> None:
        """Write the embedding layer atomically."""
        self._prepare()
        final = self.directory / _EMBED_FILE
        tmp = _tmp(final)
        try:
            with tmp.open("wb") as fh:
                np.savez(fh, times=layer.times.astype(np.float32),
                         vectors=layer.vectors.astype(np.float16),
                         embedder=np.array(layer.embedder), interval=np.array(layer.interval),
                         options_fp=np.array(layer.options_fp))
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, final)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    def load_embed(self, expect: str | None = None) -> EmbedLayer | None:
        """The embedding layer, or ``None`` if absent, unreadable, or from another ingest."""
        path = self.directory / _EMBED_FILE
        if not path.is_file():
            return None
        try:
            with np.load(path, allow_pickle=False) as data:
                fp = str(data["options_fp"]) if "options_fp" in data.files else ""
                layer = EmbedLayer(str(data["embedder"]), float(data["interval"]),
                                   data["times"].astype(np.float32), data["vectors"], fp)
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
            self._discard(path)
            return None
        return layer if expect is None or layer.options_fp == expect else None

    def save_text(self, kind: str, layer: TextLayer) -> None:
        """Write the ``ocr`` or ``captions`` layer atomically."""
        self._prepare()
        final = self.directory / _TEXT_FILES[kind]
        tmp = _tmp(final)
        payload = {"backend": layer.backend, "options_fp": layer.options_fp,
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

    def load_text(self, kind: str, expect: str | None = None) -> TextLayer | None:
        """The ``ocr`` or ``captions`` layer, or ``None`` if absent, unreadable, or stale."""
        path = self.directory / _TEXT_FILES[kind]
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            units = tuple(TextUnit(float(t), float(e), str(k), str(x))
                          for t, e, k, x in data["units"])
            layer = TextLayer(str(data["backend"]), units, str(data.get("options_fp", "")))
        except (OSError, ValueError, KeyError, TypeError):
            self._discard(path)
            return None
        return layer if expect is None or layer.options_fp == expect else None

    def status(self, expect: str | None = None) -> dict[str, str | None]:
        """Backend name per layer (``embed``, ``ocr``, ``captions``); ``None`` if not built."""
        embed = self.load_embed(expect)
        ocr, captions = self.load_text("ocr", expect), self.load_text("captions", expect)
        return {"embed": embed.embedder if embed else None,
                "ocr": ocr.backend if ocr else None,
                "captions": captions.backend if captions else None}
