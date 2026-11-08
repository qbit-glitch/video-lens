"""Frame captions from a small vision-language model running locally through mlx-vlm."""
from __future__ import annotations

import importlib
import importlib.util
import logging
import platform
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

from huggingface_hub import snapshot_download
from PIL import Image

from video_lens.config import Settings
from video_lens.index.caption_base import register_captioner

__all__ = ["CAPTION_PROMPT", "MlxVlmCaptioner", "fetch_caption_model"]

logger = logging.getLogger(__name__)

CAPTION_PROMPT = ("Describe this video frame in one or two plain sentences. Then, on a new line "
                  "starting with 'Text:', quote any text visible on screen verbatim, or write "
                  "'Text: none'.")
_MAX_WIDTH = 448  # keeps the image to a few hundred tokens
_MAX_TOKENS = 96


def fetch_caption_model(settings: Settings) -> str:
    """Download (or find in the cache) the caption model; returns its local directory."""
    return snapshot_download(settings.caption_model)


_LOADED: dict[str, tuple[Any, Any, Any]] = {}  # model id -> (model, processor, config)
_LOAD_LOCK = threading.Lock()
_GENERATE_LOCK = threading.Lock()  # MLX generation is not thread-safe


def _open_model(settings: Settings) -> tuple[Any, Any, Any]:
    mlx_vlm = importlib.import_module("mlx_vlm")  # optional dependency, so loaded by name
    utils = importlib.import_module("mlx_vlm.utils")
    path = fetch_caption_model(settings)
    model, processor = mlx_vlm.load(path)
    return model, processor, utils.load_config(path)


def _cached(settings: Settings) -> bool:
    try:
        snapshot_download(settings.caption_model, local_files_only=True)
    except (OSError, ValueError):  # LocalEntryNotFoundError is an OSError
        return False
    return True


@register_captioner("mlx-vlm")
class MlxVlmCaptioner:
    """Qwen2.5-VL (4-bit) by default; Apple Silicon only. The model loads on first use."""

    name = "mlx-vlm"

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._model: Any = None
        self._processor: Any = None
        self._config: Any = None

    def available(self) -> bool:
        """True on Apple Silicon with mlx-vlm installed and the model already downloaded."""
        if sys.platform != "darwin" or platform.machine() != "arm64":
            return False
        if importlib.util.find_spec("mlx_vlm") is None:
            return False
        return _cached(self._settings)

    def load(self) -> None:
        """Load the model (once per process and model, shared by all instances)."""
        with _LOAD_LOCK:
            if self._settings.caption_model not in _LOADED:
                _LOADED[self._settings.caption_model] = _open_model(self._settings)
            self._model, self._processor, self._config = _LOADED[self._settings.caption_model]

    def caption(self, image: Path) -> str:
        """A short description of ``image``, ending with a ``Text:`` line for on-screen text."""
        mlx_vlm = importlib.import_module("mlx_vlm")
        prompt_utils = importlib.import_module("mlx_vlm.prompt_utils")
        with _GENERATE_LOCK, tempfile.TemporaryDirectory(prefix="video-lens-cap-") as tmp:
            self.load()
            with Image.open(image) as src:
                small = src.convert("RGB")
            if small.width > _MAX_WIDTH:
                small = small.resize((_MAX_WIDTH, round(small.height * _MAX_WIDTH / small.width)),
                                     Image.Resampling.LANCZOS)
            path = Path(tmp) / "frame.jpg"
            small.save(path, "JPEG", quality=90)
            prompt = prompt_utils.apply_chat_template(self._processor, self._config, CAPTION_PROMPT,
                                         num_images=1)
            result = mlx_vlm.generate(self._model, self._processor, prompt, image=[str(path)],
                              max_tokens=_MAX_TOKENS, temperature=0.0, verbose=False)
            return str(getattr(result, "text", result)).strip()
