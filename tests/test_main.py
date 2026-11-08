"""Command-line flags that fetch models."""
from __future__ import annotations

import pytest

from video_lens.__main__ import main


def test_fetch_models_flag_prints_paths(monkeypatch: pytest.MonkeyPatch,
                                        capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr("video_lens.__main__.fetch_models", lambda _s: ["/m/a.onnx", "/m/b.json"])
    main(["--fetch-models"])
    assert capsys.readouterr().out.split() == ["/m/a.onnx", "/m/b.json"]


def test_fetch_models_failure_exits_1(monkeypatch: pytest.MonkeyPatch,
                                      capsys: pytest.CaptureFixture[str]) -> None:
    def offline(_settings: object) -> list[str]:
        raise OSError("offline")

    monkeypatch.setattr("video_lens.__main__.fetch_models", offline)
    with pytest.raises(SystemExit) as exit_info:
        main(["--fetch-models"])
    assert exit_info.value.code == 1
    assert "offline" in capsys.readouterr().err


def test_fetch_captions_flag_prints_directory(monkeypatch: pytest.MonkeyPatch,
                                              capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr("video_lens.__main__.fetch_caption_model", lambda _s: "/m/caption")
    main(["--fetch-captions"])
    assert capsys.readouterr().out.strip() == "/m/caption"
