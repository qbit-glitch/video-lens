"""Embedder protocol, registry, and the SigLIP ONNX backend's pure parts."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from video_lens.config import Settings, load_settings
from video_lens.errors import IndexUnavailable
from video_lens.index import embed_base
from video_lens.index.embed_base import EMBEDDERS, INPUT_SIZE, get_embedder, register_embedder
from video_lens.index.embed_siglip import OnnxSiglip, preprocess, tokenize


def test_index_unavailable_error_code() -> None:
    assert IndexUnavailable("x").code == "index_unavailable"


def test_preprocess_scales_to_unit_range() -> None:
    frames = np.zeros((2, INPUT_SIZE, INPUT_SIZE, 3), dtype=np.uint8)
    frames[1] = 255
    out = preprocess(frames)
    assert out.shape == (2, 3, INPUT_SIZE, INPUT_SIZE)
    assert out.dtype == np.float32
    assert out[0].max() == pytest.approx(-1.0)
    assert out[1].min() == pytest.approx(1.0)


def _tiny_tokenizer() -> Tokenizer:
    vocab = {"[UNK]": 0, "<pad>": 1, "red": 2, "blue": 3}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))  # noqa: S106
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    return tok


def test_tokenize_pads_truncates_and_lowercases() -> None:
    ids = tokenize(_tiny_tokenizer(), ["RED blue", " ".join(["red"] * 100)])
    assert ids.shape == (2, 64)
    assert ids.dtype == np.int64
    assert ids[0, :2].tolist() == [2, 3]
    assert ids[0, 2] == 1
    assert (ids[1] == 2).all()


def test_get_embedder_raises_when_none_available(monkeypatch: pytest.MonkeyPatch,
                                                 settings: Settings) -> None:
    monkeypatch.setattr(OnnxSiglip, "available", lambda self: False)
    with pytest.raises(IndexUnavailable) as err:
        get_embedder(settings)
    assert "--fetch-models" in err.value.hint


class _Stub:
    name = "stub"
    dim = 3

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def available(self) -> bool:
        return True

    def embed_images(self, frames: np.ndarray) -> np.ndarray:
        return np.zeros((len(frames), 3), dtype=np.float32)

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        return np.zeros((len(texts), 3), dtype=np.float32)


def test_registry_prefers_registered_backend(monkeypatch: pytest.MonkeyPatch,
                                             settings: Settings) -> None:
    register_embedder("stub")(_Stub)  # type: ignore[arg-type]
    monkeypatch.setattr(embed_base, "PREFERENCE", ("stub",))
    try:
        assert get_embedder(settings).name == "stub"
    finally:
        EMBEDDERS.pop("stub", None)


def _model_cached(settings: Settings) -> bool:
    return OnnxSiglip(settings).available()


@pytest.mark.slow
def test_real_siglip_ranks_colors() -> None:
    settings = load_settings({})
    if not _model_cached(settings):
        pytest.skip("SigLIP ONNX models are not cached; run video-lens-mcp --fetch-models")
    emb = OnnxSiglip(settings)
    frames = np.zeros((3, INPUT_SIZE, INPUT_SIZE, 3), dtype=np.uint8)
    frames[0, ..., 0] = 255
    frames[1, ..., 2] = 255
    frames[2, ..., 1] = 255
    sims = emb.embed_texts(["a red screen", "a blue screen", "a green screen"]) @ \
        emb.embed_images(frames).T
    assert sims.argmax(axis=1).tolist() == [0, 1, 2]
    assert np.allclose(np.linalg.norm(emb.embed_images(frames), axis=1), 1.0, atol=1e-3)



def test_sessions_are_shared_between_instances(monkeypatch: pytest.MonkeyPatch,
                                               settings: Settings) -> None:
    from video_lens.index import embed_siglip

    opened: list[str] = []

    def fake_open(s: Settings) -> tuple[str, str, str, str]:
        opened.append(s.index_model)
        return ("vision", "text", "tokenizer", "counter")

    monkeypatch.setattr(embed_siglip, "_open_sessions", fake_open)
    monkeypatch.setattr(embed_siglip, "_LOADED", {})
    first, second = OnnxSiglip(settings), OnnxSiglip(settings)
    first.load()
    second.load()
    assert opened == [settings.index_model]


@pytest.mark.slow
def test_real_tokenizer_counts_tokens_and_flags_unreadable_scripts() -> None:
    from video_lens.index.retrieve import option_queries

    settings = load_settings({})
    emb = OnnxSiglip(settings)
    if not emb.available():
        pytest.skip("SigLIP ONNX models are not cached; run video-lens-mcp --fetch-models")
    russian = "Какого цвета машина в конце видео и что рядом с ней? " * 3
    assert emb.count_tokens(russian) > emb.count_tokens("What colour is the car at the end? " * 3)
    assert emb.understands("a red car on a road") is True
    assert emb.understands("一只红色的汽车") is False
    [query] = option_queries(russian, ["зебра"], count_tokens=emb.count_tokens,
                             max_tokens=emb.max_tokens)
    assert query.endswith("зебра") and emb.count_tokens(query) <= emb.max_tokens
