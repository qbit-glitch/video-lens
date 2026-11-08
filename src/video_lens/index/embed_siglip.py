"""SigLIP image/text embeddings through onnxruntime (no torch), downloaded once from the Hub."""
from __future__ import annotations

import logging
import threading
from collections.abc import Sequence
from typing import Any

import numpy as np
from huggingface_hub import hf_hub_download

from video_lens.config import Settings
from video_lens.index.embed_base import INPUT_SIZE, register_embedder

__all__ = ["OnnxSiglip", "fetch_models", "models_cached", "preprocess", "tokenize"]

logger = logging.getLogger(__name__)

_FILES = ("onnx/vision_model.onnx", "onnx/text_model.onnx", "tokenizer.json")
_TEXT_LEN = 64  # SigLIP's text tower was trained on 64 tokens
_PAD_ID = 1
_BATCH = 32


def fetch_models(settings: Settings) -> list[str]:
    """Download (or find in the cache) the model files; returns their local paths."""
    return [hf_hub_download(settings.index_model, name) for name in _FILES]


def _cached(settings: Settings) -> list[str] | None:
    try:
        return [hf_hub_download(settings.index_model, name, local_files_only=True)
                for name in _FILES]
    except (OSError, ValueError):  # LocalEntryNotFoundError is an OSError
        return None


def models_cached(settings: Settings) -> bool:
    """True when the model files are already on disk (no network is used to find out)."""
    return _cached(settings) is not None


def preprocess(frames: np.ndarray) -> np.ndarray:
    """uint8 NHWC to float32 NCHW scaled to [-1, 1] (SigLIP's mean/std of 0.5)."""
    scaled = (frames.astype(np.float32) / 255.0 - 0.5) / 0.5
    out: np.ndarray = np.ascontiguousarray(scaled.transpose(0, 3, 1, 2))
    return out


def tokenize(tokenizer: Any, texts: Sequence[str]) -> np.ndarray:
    """Lowercase, pad and truncate to 64 ids (int64), as the text tower expects."""
    tokenizer.enable_padding(length=_TEXT_LEN, pad_id=_PAD_ID)
    tokenizer.enable_truncation(_TEXT_LEN)
    encoded = tokenizer.encode_batch([t.lower() for t in texts])
    return np.array([e.ids for e in encoded], dtype=np.int64)


_LOADED: dict[str, tuple[Any, Any, Any, Any]] = {}  # id -> (vision, text, tokenizer, counter)
_LOAD_LOCK = threading.Lock()


def _open_sessions(settings: Settings) -> tuple[Any, Any, Any, Any]:
    import onnxruntime as ort
    from tokenizers import Tokenizer

    vision, text, tok = fetch_models(settings)
    providers = ["CPUExecutionProvider"]
    return (ort.InferenceSession(vision, providers=providers),
            ort.InferenceSession(text, providers=providers), Tokenizer.from_file(tok),
            Tokenizer.from_file(tok))  # the last one never pads or truncates: for counting


def _unit(rows: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(rows, axis=1, keepdims=True)
    unit: np.ndarray = (rows / np.maximum(norm, 1e-12)).astype(np.float32)
    return unit


@register_embedder("onnx-siglip")
class OnnxSiglip:
    """SigLIP base (224 px) with vision and text towers as separate ONNX sessions."""

    dim = 768
    max_tokens = _TEXT_LEN

    def __init__(self, settings: Settings) -> None:
        self.name = f"onnx-siglip:{settings.index_model}"  # vectors are only comparable per model
        self._settings = settings
        self._vision: Any = None
        self._text: Any = None
        self._tokenizer: Any = None
        self._counter: Any = None

    def available(self) -> bool:
        """True when the model files are cached, or can be downloaded now."""
        if _cached(self._settings) is not None:
            return True
        try:
            fetch_models(self._settings)
        except Exception as exc:  # network, auth, disk: any failure means "not available"
            logger.warning("cannot fetch %s: %s", self._settings.index_model, exc)
            return False
        return True

    def load(self) -> None:
        """Open the model sessions (once per process and model, shared by all instances)."""
        with _LOAD_LOCK:
            if self._settings.index_model not in _LOADED:
                _LOADED[self._settings.index_model] = _open_sessions(self._settings)
            (self._vision, self._text, self._tokenizer,
             self._counter) = _LOADED[self._settings.index_model]

    def count_tokens(self, text: str) -> int:
        """How many tokens ``text`` takes in the text tower (including its end marker)."""
        self.load()
        return len(self._counter.encode(text.lower()).ids)

    def understands(self, text: str) -> bool:
        """False when most of the text is outside the tokenizer's vocabulary (e.g. Chinese)."""
        self.load()
        encoding = self._counter.encode(text.lower())
        unknown = self._counter.token_to_id("<unk>")
        words = [i for i, special in zip(encoding.ids, encoding.special_tokens_mask, strict=True)
                 if not special]
        return unknown is None or not words or words.count(unknown) * 2 < len(words)

    def embed_images(self, frames: np.ndarray) -> np.ndarray:
        """Unit-norm image vectors for ``(n, 224, 224, 3)`` uint8 frames."""
        if frames.shape[1:] != (INPUT_SIZE, INPUT_SIZE, 3):
            raise ValueError(f"frames must be (n, {INPUT_SIZE}, {INPUT_SIZE}, 3)")
        self.load()
        out = [self._vision.run(None, {"pixel_values": preprocess(frames[i:i + _BATCH])})[1]
               for i in range(0, len(frames), _BATCH)]
        return _unit(np.concatenate(out)) if out else np.zeros((0, self.dim), np.float32)

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Unit-norm text vectors."""
        self.load()
        out = [self._text.run(None, {"input_ids": tokenize(self._tokenizer,
                                                           texts[i:i + _BATCH])})[1]
               for i in range(0, len(texts), _BATCH)]
        return _unit(np.concatenate(out)) if out else np.zeros((0, self.dim), np.float32)
