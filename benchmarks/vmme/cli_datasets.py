"""``select`` and ``fetch`` for the datasets other than Video-MME (MMVU, MVBench)."""
from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from benchmarks.vmme import state
from benchmarks.vmme.acquire import FetchedVideo, fetch_all, remote_zip_opener
from benchmarks.vmme.data import DataError, VideoMeta
from benchmarks.vmme.sources import (
    DATASET_IDS,
    Loaded,
    download_direct,
    load_mmvu,
    load_mvbench,
    sample_stratified,
)
from benchmarks.vmme.split import make_split, write_split
from video_lens.config import Settings

__all__ = ["DATASETS", "fetch_dataset", "select_dataset", "write_fetched"]

DATASETS = tuple(DATASET_IDS)


def _load(dataset: str, deps: Mapping[str, Any]) -> Loaded:
    fetch_json = deps.get("fetch_json")
    kwargs: dict[str, Any] = {} if fetch_json is None else {"fetch_json": fetch_json}
    if dataset == "mmvu":
        return load_mmvu(**kwargs)
    if dataset == "mvbench":
        return load_mvbench(opener=deps.get("opener", remote_zip_opener), **kwargs)
    raise DataError(f"unknown dataset {dataset!r}; choose one of {', '.join(DATASETS)}")


def select_dataset(dataset: str, paths: state.Paths, *, max_videos: int, seed: int,
                   dev_fraction: float, deps: Mapping[str, Any]) -> str:
    """Sample the dataset and write ``selection.json`` and the frozen ``split.json``."""
    loaded = _load(dataset, deps)
    group = (lambda v: v.domain) if dataset == "mmvu" else (lambda v: v.sub_category)
    chosen = sample_stratified(loaded.videos, group, max_videos or len(loaded.videos), seed)
    keep = {v.video_key for v in chosen}
    excluded = {**loaded.excluded,
                **{v.video_key: "not sampled (max-videos)" for v in loaded.videos
                   if v.video_key not in keep}}
    criteria: dict[str, object] = {"dataset": loaded.dataset, "max_videos": max_videos or None,
                                   "candidates": len(loaded.videos)}
    split = make_split(sorted(keep), seed, dev_fraction, criteria)
    state.save_selection(paths.selection, chosen, {}, excluded, (0.0, 0.0), "n/a")
    checksum = write_split(split, paths.split)
    return (f"{loaded.dataset}: {len(chosen)} of {len(loaded.videos)} usable videos "
            f"({len(split.dev)} dev, {len(split.test)} test), {len(excluded)} excluded; "
            f"split checksum {checksum[:12]}")


def fetch_dataset(dataset: str, videos: list[VideoMeta], paths: state.Paths, settings: Settings,
                  *, workers: int, deps: Mapping[str, Any]) -> dict[str, FetchedVideo]:
    """Fetch the selected videos (HTTP for MMVU, zip range reads for MVBench)."""
    dest = paths.work / "videos"
    if dataset == "mmvu":
        url_opener = deps.get("url_opener")

        def direct(meta: VideoMeta, folder: Path) -> Path:
            return download_direct(meta.url, folder / f"{meta.youtube_id}.mp4", url_opener)

        return fetch_all(videos, dest, {}, settings, workers=workers, fallback_fn=direct)
    index = _load(dataset, deps).index
    return fetch_all(videos, dest, index, settings, workers=workers,
                     opener=deps.get("opener", remote_zip_opener), ytdlp_fallback=False)


def write_fetched(path: Path, got: Mapping[str, FetchedVideo]) -> int:
    """Write ``fetched.json`` (same shape as the Video-MME command); returns the success count."""
    summary = {k: {"path": str(v.path) if v.path else None, "source": v.source, "error": v.error,
                   "duration": v.duration} for k, v in sorted(got.items())}
    path.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return sum(1 for v in got.values() if v.path)

