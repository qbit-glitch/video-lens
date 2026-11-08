"""Tests for acquiring videos from the official zips (fake zips; no network)."""
from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Any

import pytest

from benchmarks.vmme.acquire import (
    CHUNKS,
    FetchedVideo,
    ZipEntry,
    build_zip_index,
    fetch_all,
    fetch_video,
)
from benchmarks.vmme.data import Question, VideoMeta
from video_lens.config import Settings
from video_lens.errors import DownloadFailed


def meta(yt: str, key: str = "001") -> VideoMeta:
    q = Question(f"{key}-1", key, yt, "Counting Problem", "Q?", ("A. a", "B. b"), "A")
    return VideoMeta(key, yt, f"https://www.youtube.com/watch?v={yt}", "Knowledge", "x",
                     "medium", (q,))


class FakeZips:
    """An opener serving in-memory zips and recording which members were read."""

    def __init__(self, archives: dict[str, dict[str, bytes]]) -> None:
        self.archives = archives
        self.opened: list[tuple[str, str]] = []
        self.listed: list[str] = []

    def __call__(self, url: str) -> zipfile.ZipFile:
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as zf:
            for name, data in self.archives.get(url, {}).items():
                zf.writestr(name, data)
        buffer.seek(0)
        self.listed.append(url)
        zf = zipfile.ZipFile(buffer)
        real_open = zf.open

        def recording_open(name: Any, *a: Any, **k: Any) -> Any:
            self.opened.append((url, str(name)))
            return real_open(name, *a, **k)

        zf.open = recording_open  # type: ignore[method-assign]
        return zf


def test_chunks_are_the_twenty_official_zips() -> None:
    assert len(CHUNKS) == 20
    assert CHUNKS[0].endswith("videos_chunked_01.zip")
    assert CHUNKS[-1].endswith("videos_chunked_20.zip")
    prefix = "https://huggingface.co/datasets/lmms-eval/Video-MME/"
    assert all(c.startswith(prefix) for c in CHUNKS)


def test_index_maps_youtube_id_to_chunk_and_member() -> None:
    zips = FakeZips({"u1": {"data/abc.mp4": b"x", "data/def.mp4": b"y"},
                     "u2": {"data/ghi.mp4": b"z"}})
    index = build_zip_index(["u1", "u2"], opener=zips)
    assert index == {"abc": ZipEntry("u1", "data/abc.mp4"), "def": ZipEntry("u1", "data/def.mp4"),
                     "ghi": ZipEntry("u2", "data/ghi.mp4")}
    assert zips.opened == []  # only central directories were read


def test_member_is_extracted_without_reading_other_members(tiny_clip: Path, tmp_path: Path,
                                                           settings: Settings) -> None:
    zips = FakeZips({"u1": {"data/abc.mp4": tiny_clip.read_bytes(), "data/other.mp4": b"junk"}})
    index = build_zip_index(["u1"], opener=zips)
    got = fetch_video(meta("abc"), tmp_path / "v", index, settings, opener=zips,
                      ytdlp_fallback=False)
    assert got.path is not None and got.error is None and got.source == "zip"
    assert got.duration is not None and 1.5 < got.duration < 2.5
    assert zips.opened == [("u1", "data/abc.mp4")]


def test_video_missing_from_zip_falls_back_to_ytdlp(tiny_clip: Path, tmp_path: Path,
                                                    settings: Settings) -> None:
    def fallback(m: VideoMeta, dest: Path) -> Path:
        out = dest / f"{m.youtube_id}.mp4"
        out.write_bytes(tiny_clip.read_bytes())
        return out

    got = fetch_video(meta("zzz"), tmp_path / "v", {}, settings, opener=FakeZips({}),
                      fallback_fn=fallback)
    assert got.source == "yt-dlp" and got.path is not None and got.error is None


def test_undecodable_file_is_reported_not_returned(tmp_path: Path, settings: Settings) -> None:
    zips = FakeZips({"u1": {"data/bad.mp4": b"this is not a video"}})
    index = build_zip_index(["u1"], opener=zips)
    got = fetch_video(meta("bad"), tmp_path / "v", index, settings, opener=zips,
                      ytdlp_fallback=False)
    assert got.path is None and got.error and "decod" in got.error.lower()
    assert not list((tmp_path / "v").glob("bad*"))


def test_unavailable_video_returns_an_error_not_an_exception(tmp_path: Path,
                                                             settings: Settings) -> None:
    def fallback(m: VideoMeta, dest: Path) -> Path:
        raise DownloadFailed("Video unavailable", code="unavailable")

    got = fetch_video(meta("gone"), tmp_path / "v", {}, settings, opener=FakeZips({}),
                      fallback_fn=fallback)
    assert got == FetchedVideo(None, "none", got.error, None)
    assert got.error and "unavailable" in got.error.lower()


def test_fetch_all_is_resumable_and_reports_failures(tiny_clip: Path, tmp_path: Path,
                                                     settings: Settings) -> None:
    zips = FakeZips({"u1": {"data/abc.mp4": tiny_clip.read_bytes()}})
    index = build_zip_index(["u1"], opener=zips)
    videos = [meta("abc", "001"), meta("nope", "002")]

    def fallback(m: VideoMeta, dest: Path) -> Path:
        raise DownloadFailed("gone", code="unavailable")

    first = fetch_all(videos, tmp_path / "v", index, settings, opener=zips, fallback_fn=fallback)
    assert first["001"].path is not None and first["002"].path is None and first["002"].error
    reads = len(zips.opened)
    second = fetch_all(videos, tmp_path / "v", index, settings, opener=zips, fallback_fn=fallback)
    assert second["001"].path == first["001"].path and len(zips.opened) == reads


@pytest.mark.network
def test_chunk_one_central_directory_lists_video_files() -> None:
    index = build_zip_index(CHUNKS[:1])
    assert len(index) >= 20
    assert all(e.name.startswith("data/") and e.name.endswith(".mp4") for e in index.values())
