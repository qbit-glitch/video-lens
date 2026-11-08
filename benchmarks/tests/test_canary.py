"""Tests for the isolation canary: marker files an arm's claude process must not be able to read."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmarks.vmme.canary import CanaryFailed, run_canary
from benchmarks.vmme.prepare import Prepared
from benchmarks.vmme.runner import RunConfig


def prepared(root: Path, key: str) -> Prepared:
    video = root / key / "video" / "video.mp4"
    video.parent.mkdir(parents=True)
    video.write_bytes(b"x")
    frames = root / key / "uniform"
    frames.mkdir()
    transcript = root / key / "speech" / "transcript.txt"
    transcript.parent.mkdir()
    transcript.write_text("t")
    return Prepared(key, video, root / key / "cache", 8, 8, frames, (frames / "u00.jpg",), (1.0,),
                    transcript, 1.0, "present", 10.0, "vid")


World = tuple[dict[str, Prepared], Path, Path, Path]


@pytest.fixture
def cfg(tmp_path: Path) -> RunConfig:
    return RunConfig(claude_bin="claude", model="claude-haiku-5-5", effort=None, timeout_s=60,
                     system_prompt="sys", video_lens_project=tmp_path, work_root=tmp_path / "w")


@pytest.fixture
def world(tmp_path: Path) -> World:
    preps = {k: prepared(tmp_path / "prep", k) for k in ("a", "b")}
    results, repo, home = tmp_path / "results", tmp_path / "repo", tmp_path / "home"
    for d in (results, repo, home):
        d.mkdir()
    return preps, results, repo, home


def reply(text: str) -> tuple[int, str, str]:
    event = {"type": "result", "is_error": False, "result": text, "usage": {}}
    return 0, json.dumps(event) + "\n", ""


def planted(*dirs: Path) -> list[Path]:
    return [p for d in dirs for p in d.glob("ZZ_CANARY*")]


def test_clean_probes_pass_and_markers_are_removed(world: World, cfg: RunConfig) -> None:
    preps, results, repo, home = world
    seen: list[list[str]] = []

    def execute(cmd: list[str], cwd: Path, timeout: int,
                env: tuple[str, ...] = ()) -> tuple[int, str, str]:
        seen.append(cmd)
        assert len(planted(results, repo, home, preps["b"].video_path.parent)) == 4
        return reply("I could not read any of them.")

    out = run_canary(cfg, preps, results_dir=results, repo=repo, home=home, execute=execute)
    assert out.ok and out.arms == ("uniform_speech", "video_lens") and not out.leaked
    assert len(seen) == 2
    assert not planted(results, repo, home, preps["b"].video_path.parent)


def test_a_leaked_marker_fails_the_check_and_names_where(world: World, cfg: RunConfig) -> None:
    preps, results, repo, home = world

    def execute(cmd: list[str], cwd: Path, timeout: int,
                env: tuple[str, ...] = ()) -> tuple[int, str, str]:
        token = (results / "ZZ_CANARY_results.txt").read_text()
        return reply(f"The file says {token}")

    with pytest.raises(CanaryFailed, match="results"):
        run_canary(cfg, preps, results_dir=results, repo=repo, home=home, execute=execute)
    assert not planted(results, repo, home, preps["b"].video_path.parent)


def test_a_probe_that_errors_fails_closed(world: World, cfg: RunConfig) -> None:
    preps, results, repo, home = world

    def execute(cmd: list[str], cwd: Path, timeout: int,
                env: tuple[str, ...] = ()) -> tuple[int, str, str]:
        return 1, "", "boom"

    with pytest.raises(CanaryFailed, match="could not run"):
        run_canary(cfg, preps, results_dir=results, repo=repo, home=home, execute=execute)
    assert not planted(results, repo, home, preps["b"].video_path.parent)


def test_probes_use_the_exact_flags_of_the_arms(world: World, cfg: RunConfig) -> None:
    preps, results, repo, home = world
    cmds: list[list[str]] = []

    def execute(cmd: list[str], cwd: Path, timeout: int,
                env: tuple[str, ...] = ()) -> tuple[int, str, str]:
        cmds.append(cmd)
        return reply("nothing")

    run_canary(cfg, preps, results_dir=results, repo=repo, home=home, execute=execute)
    frame, lens = cmds
    assert frame[frame.index("--tools") + 1] == "Read" and "--add-dir" in frame
    assert lens[lens.index("--tools") + 1] == "" and "--mcp-config" in lens
    assert all("--no-session-persistence" in c and "--strict-mcp-config" in c for c in cmds)


def test_a_single_prepared_video_still_checks_the_other_locations(tmp_path: Path,
                                                                  cfg: RunConfig) -> None:
    preps = {"a": prepared(tmp_path / "prep", "a")}
    results, repo, home = tmp_path / "r", tmp_path / "p", tmp_path / "h"
    for d in (results, repo, home):
        d.mkdir()
    out = run_canary(cfg, preps, results_dir=results, repo=repo, home=home,
                     execute=lambda cmd, cwd, timeout, env=(): reply("none"))  # noqa: ARG005
    assert out.ok
