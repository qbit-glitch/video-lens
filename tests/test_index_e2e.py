"""End to end with the real SigLIP model (skipped when it is not downloaded)."""
from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from index_fakes import build_color_video
from mcp_helpers import LazyClient, call, images, ingest_and_wait, texts
from video_lens.config import Settings
from video_lens.index.embed_siglip import models_cached
from video_lens.server import build_server

pytestmark = pytest.mark.slow
MakeVideo = Callable[[str], Path]


@pytest.fixture
def real_client(settings: Settings) -> LazyClient:
    if not models_cached(settings):
        pytest.skip("SigLIP ONNX models are not downloaded (video-lens-mcp --fetch-models)")
    return LazyClient(build_server(settings))


async def _watch(client: LazyClient, video: Path) -> str:
    result = await ingest_and_wait(client, str(video), transcribe=False)
    match = re.search(r"video_id: ([0-9a-f]{12})", texts(result))
    assert match, texts(result)
    return match.group(1)


@pytest.mark.asyncio
async def test_real_find_locates_color_segment(real_client: LazyClient, tmp_path: Path) -> None:
    video = build_color_video(tmp_path / "rgb.mp4", ["red", "green", "blue"], 4.0)
    vid = await _watch(real_client, video)
    result = await call(real_client, "video_find", video_id=vid, query="a blue screen",
                        max_results=3)
    assert not result.is_error, texts(result)
    first = re.search(r"#1 @(\d\d):(\d\d):(\d\d)", texts(result))
    assert first is not None
    seconds = int(first[1]) * 3600 + int(first[2]) * 60 + int(first[3])
    assert 8 <= seconds < 12, texts(result)
    assert images(result)


@pytest.mark.asyncio
async def test_real_evidence_on_corpus_slides(real_client: LazyClient,
                                              make_video: MakeVideo) -> None:
    vid = await _watch(real_client, make_video("slides_static"))
    result = await call(real_client, "video_evidence", video_id=vid,
                        question="What does the slide show?")
    assert not result.is_error, texts(result)
    assert "route:" in texts(result) and images(result)


@pytest.mark.asyncio
async def test_real_20min_index_time_budget(real_client: LazyClient,
                                            make_video: MakeVideo) -> None:
    vid = await _watch(real_client, make_video("long_20min"))
    started = time.monotonic()
    result = await call(real_client, "video_index", video_id=vid, layers="embed",
                        wait_seconds=55)
    text = texts(result)
    for _ in range(60):
        if "embed ✓" in text:
            break
        match = re.search(r"job_id: (\w+)", text)
        assert match, text
        time.sleep(2)
        text = texts(await call(real_client, "video_status", job_id=match.group(1)))
    elapsed = time.monotonic() - started
    assert "embed ✓" in text, text
    frames = int(re.search(r"\((\d+) frames", text)[1])  # type: ignore[index]
    assert 1000 <= frames <= 2200
    assert elapsed < 120, f"index took {elapsed:.0f}s"
    logging.getLogger(__name__).info("20-minute video: %d frames indexed in %.1fs", frames, elapsed)
