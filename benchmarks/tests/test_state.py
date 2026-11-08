"""Unit tests for the freeze guard, one condition at a time."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

import benchmarks.vmme.scoring as scoring
from benchmarks.vmme.state import (
    SYSTEM_PROMPT,
    FreezeError,
    Paths,
    check_freeze,
    make_freeze,
    split_checksum,
)


@pytest.fixture
def paths(tmp_path: Path) -> Paths:
    p = Paths(tmp_path / "res", tmp_path / "work", tmp_path / "pub.json")
    p.results.mkdir()
    p.split.write_text(json.dumps({"checksum": "abc"}))
    freeze = make_freeze(head="deadbeef", split_sum="abc", model="m1", claude_version="1.0",
                         schedule_seed=5)
    p.freeze.write_text(json.dumps(freeze))
    return p


def test_a_matching_world_passes_and_returns_the_record(paths: Paths) -> None:
    record = check_freeze(paths, "m1", dirty=[], code_changes=[])
    assert record["git_commit"] == "deadbeef" and record["schedule_seed"] == 5
    assert record["system_prompt_sha256"] == hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()


@pytest.mark.parametrize(("kwargs", "needle"), [
    ({"dirty": [" M code.py"]}, "uncommitted"),
    ({"code_changes": ["src/video_lens/frames.py"]}, "code changed"),
])
def test_uncommitted_or_changed_code_is_refused(paths: Paths, kwargs: dict[str, list[str]],
                                                needle: str) -> None:
    base: dict[str, list[str]] = {"dirty": [], "code_changes": []}
    with pytest.raises(FreezeError, match=needle):
        check_freeze(paths, "m1", **{**base, **kwargs})


def test_a_different_split_is_refused(paths: Paths) -> None:
    paths.split.write_text(json.dumps({"checksum": "different"}))
    with pytest.raises(FreezeError, match="split"):
        check_freeze(paths, "m1", dirty=[], code_changes=[])


def test_a_changed_prompt_is_refused(paths: Paths, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(scoring, "PROMPT_INSTRUCTION", scoring.PROMPT_INSTRUCTION + " Quickly.")
    with pytest.raises(FreezeError, match="prompt"):
        check_freeze(paths, "m1", dirty=[], code_changes=[])


def test_a_changed_system_prompt_is_refused(paths: Paths, monkeypatch: pytest.MonkeyPatch) -> None:
    import benchmarks.vmme.state as state
    monkeypatch.setattr(state, "SYSTEM_PROMPT", SYSTEM_PROMPT + " Be fast.")
    with pytest.raises(FreezeError, match="system prompt"):
        check_freeze(paths, "m1", dirty=[], code_changes=[])


def test_a_different_model_is_refused(paths: Paths) -> None:
    with pytest.raises(FreezeError, match="model"):
        check_freeze(paths, "m2", dirty=[], code_changes=[])


def test_no_freeze_record_is_refused(paths: Paths) -> None:
    paths.freeze.unlink()
    with pytest.raises(FreezeError, match="freeze"):
        check_freeze(paths, "m1", dirty=[], code_changes=[])


def test_split_checksum_reads_the_stored_value(paths: Paths) -> None:
    assert split_checksum(paths.split) == "abc"
