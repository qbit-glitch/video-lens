"""Index models and their atomic on-disk files."""
from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

from video_lens.index.layers import IndexFiles
from video_lens.index.models import EmbedLayer, Moment, TextLayer, TextUnit


def _embed(n: int = 4, seed: int = 0) -> EmbedLayer:
    rng = np.random.default_rng(seed)
    vectors = rng.normal(size=(n, 8)).astype(np.float16)
    return EmbedLayer("fake", 2.0, np.arange(n, dtype=np.float32) * 2.0, vectors)


def test_embed_roundtrip(tmp_path: Path) -> None:
    files = IndexFiles(tmp_path / "index")
    layer = _embed()
    files.save_embed(layer)
    loaded = files.load_embed()
    assert loaded is not None
    assert loaded.embedder == "fake" and loaded.interval == 2.0
    assert np.array_equal(loaded.times, layer.times)
    assert np.array_equal(loaded.vectors, layer.vectors)
    assert loaded.vectors.dtype == np.float16 and loaded.times.dtype == np.float32


def test_text_roundtrip_and_kind_isolation(tmp_path: Path) -> None:
    files = IndexFiles(tmp_path / "index")
    ocr = TextLayer("apple-vision", (TextUnit(1.0, 3.0, "ocr", "HELLO"),))
    cap = TextLayer("mlx-vlm", (TextUnit(2.0, 2.0, "caption", "a red room"),))
    files.save_text("ocr", ocr)
    files.save_text("captions", cap)
    assert files.load_text("ocr") == ocr
    assert files.load_text("captions") == cap


def test_missing_layers_load_as_none(tmp_path: Path) -> None:
    files = IndexFiles(tmp_path / "index")
    assert files.load_embed() is None and files.load_text("ocr") is None


def test_corrupt_layer_loads_as_none_and_is_removed(tmp_path: Path) -> None:
    directory = tmp_path / "index"
    files = IndexFiles(directory)
    files.save_embed(_embed())
    files.save_text("ocr", TextLayer("x", ()))
    (directory / "embed.npz").write_bytes(b"not a zip")
    (directory / "ocr.json").write_text("{broken", encoding="utf-8")
    assert files.load_embed() is None and files.load_text("ocr") is None
    assert not (directory / "embed.npz").exists() and not (directory / "ocr.json").exists()


def test_status_reports_layers(tmp_path: Path) -> None:
    files = IndexFiles(tmp_path / "index")
    assert files.status() == {"embed": None, "ocr": None, "captions": None}
    files.save_embed(_embed())
    files.save_text("ocr", TextLayer("apple-vision", ()))
    assert files.status() == {"embed": "fake", "ocr": "apple-vision", "captions": None}


def test_concurrent_saves_never_leave_partial_file(tmp_path: Path) -> None:
    files = IndexFiles(tmp_path / "index")
    errors: list[BaseException] = []

    def writer(seed: int) -> None:
        try:
            for i in range(20):
                files.save_embed(_embed(seed=seed + i))
                assert files.load_embed() is not None
        except BaseException as exc:  # surfaced below
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(s * 100,)) for s in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert files.load_embed() is not None


def test_moment_defaults() -> None:
    m = Moment(1.0, 0.5, ("visual",))
    assert m.option is None


def test_truncated_npz_loads_as_none(tmp_path: Path) -> None:
    directory = tmp_path / "index"
    files = IndexFiles(directory)
    files.save_embed(_embed(n=50))
    path = directory / "embed.npz"
    path.write_bytes(path.read_bytes()[:200])  # a crash mid-copy leaves a cut zip
    assert files.load_embed() is None
    assert not path.exists()


def test_options_fp_roundtrip_and_mismatch_reads_as_missing(tmp_path: Path) -> None:
    files = IndexFiles(tmp_path / "index")
    files.save_embed(EmbedLayer("fake", 2.0, np.zeros(1, np.float32), np.zeros((1, 8), np.float16),
                                options_fp="abc"))
    files.save_text("ocr", TextLayer("o", (), options_fp="abc"))
    assert files.load_embed("abc") is not None and files.load_text("ocr", "abc") is not None
    assert files.load_embed("other") is None and files.load_text("ocr", "other") is None
    assert files.load_embed() is not None  # no expectation: any layer is returned
    assert files.status("other") == {"embed": None, "ocr": None, "captions": None}


def test_save_into_removed_video_dir_raises_not_found(tmp_path: Path) -> None:
    import pytest

    from video_lens.errors import NotFound

    files = IndexFiles(tmp_path / "gone-video" / "index")
    with pytest.raises(NotFound):
        files.save_embed(_embed())
    with pytest.raises(NotFound):
        files.save_text("ocr", TextLayer("o", ()))
    assert not (tmp_path / "gone-video").exists()
