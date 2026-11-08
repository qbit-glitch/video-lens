"""Tests for the doctor command."""
from __future__ import annotations

import shutil
from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest

from video_lens.__main__ import main
from video_lens.config import Settings
from video_lens.doctor import Check, format_report, run_doctor, ytdlp_age_days


def by_name(checks: list[Check]) -> dict[str, Check]:
    return {c.name: c for c in checks}


def test_doctor_reports_missing_ffmpeg_with_fix(settings: Settings,
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    real = shutil.which
    monkeypatch.setattr(shutil, "which",
                        lambda name, *a, **k: None if name in {"ffmpeg", "ffprobe"}
                        else real(name, *a, **k))
    checks = by_name(run_doctor(settings))
    assert checks["ffmpeg"].ok is False
    assert checks["ffmpeg"].fix and "ffmpeg" in checks["ffmpeg"].fix
    assert checks["ffprobe"].ok is False
    assert checks["ffmpeg"].required is True


def test_doctor_ok_on_this_machine_for_required_tools(settings: Settings) -> None:
    checks = run_doctor(settings)
    failed = [c for c in checks if c.required and not c.ok]
    assert failed == [], failed
    names = {c.name for c in checks}
    assert {"python", "ffmpeg", "ffprobe", "yt-dlp", "faster-whisper", "cache directory",
            "disk space", "whisper model"} <= names


def test_unwritable_cache_dir_is_reported(settings: Settings, tmp_path: Path) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_text("a file, not a folder")
    broken = replace(settings, cache_dir=blocker / "cache")
    check = by_name(run_doctor(broken))["cache directory"]
    assert check.ok is False and check.fix


def test_whisper_model_check_says_what_will_download(settings: Settings,
                                                     monkeypatch: pytest.MonkeyPatch,
                                                     tmp_path: Path) -> None:
    monkeypatch.setenv("HF_HOME", str(tmp_path / "empty-hf"))
    check = by_name(run_doctor(replace(settings, whisper_model="small")))["whisper model"]
    assert check.required is False
    assert "download" in check.detail.lower() and "MB" in check.detail


def test_ytdlp_age_days() -> None:
    assert ytdlp_age_days("2026.10.26", date(2026, 11, 8)) == 13
    assert ytdlp_age_days("not-a-version", date(2026, 11, 8)) is None
    assert ytdlp_age_days("2026.13.40", date(2026, 11, 8)) is None


def test_format_report_shows_status_fix_and_summary() -> None:
    report = format_report([
        Check("ffmpeg", True, "ffmpeg 7.1", None),
        Check("ffprobe", False, "not found", "brew install ffmpeg"),
        Check("mlx-whisper", False, "not installed", "uv sync --extra mlx", required=False),
    ])
    assert "ffmpeg" in report and "brew install ffmpeg" in report
    assert "1 required check(s) failed" in report
    assert "optional" in report.lower()
    assert "All required checks passed" in format_report([Check("x", True, "fine", None)])


def test_doctor_flag_prints_report_and_exits_cleanly(capsys: pytest.CaptureFixture[str],
                                                     monkeypatch: pytest.MonkeyPatch,
                                                     tmp_path: Path) -> None:
    monkeypatch.setenv("VIDEO_LENS_CACHE", str(tmp_path / "cache"))
    main(["--doctor"])
    out = capsys.readouterr().out
    assert "video-lens doctor" in out and "ffmpeg" in out


def test_doctor_flag_exits_nonzero_when_a_required_check_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    real = shutil.which
    monkeypatch.setattr(shutil, "which",
                        lambda name, *a, **k: None if name == "ffmpeg" else real(name, *a, **k))
    monkeypatch.setenv("VIDEO_LENS_CACHE", str(tmp_path / "cache"))
    with pytest.raises(SystemExit) as exit_info:
        main(["--doctor"])
    assert exit_info.value.code == 1
    assert "brew install ffmpeg" in capsys.readouterr().out


def test_doctor_reports_index_checks_as_optional(settings: Settings,
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("video_lens.doctor.models_cached", lambda _s: False)
    checks = by_name(run_doctor(settings))
    for name in ("index-embedder", "index-ocr", "index-captions"):
        assert name in checks and checks[name].required is False, name
    assert checks["index-embedder"].ok is False
    assert checks["index-embedder"].fix and "--fetch-models" in checks["index-embedder"].fix
    report = format_report(list(checks.values()))
    assert "index-embedder (optional)" in report
