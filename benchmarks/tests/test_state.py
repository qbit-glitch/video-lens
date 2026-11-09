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

INPUTS = {"selection_sha256": "s1", "published_sha256": "p1", "prepared_sha256": "d1",
          "effort": "", "timeout_s": "900", "whisper_model": "small", "claude_version": "1.0"}


@pytest.fixture
def paths(tmp_path: Path) -> Paths:
    p = Paths(tmp_path / "res", tmp_path / "work", tmp_path / "pub.json")
    p.results.mkdir()
    p.split.write_text(json.dumps({"checksum": "abc"}))
    freeze = make_freeze(head="deadbeef", split_sum="abc", model="m1", schedule_seed=5,
                         max_hours=5.0, inputs=INPUTS)
    p.freeze.write_text(json.dumps(freeze))
    return p


def test_a_matching_world_passes_and_returns_the_record(paths: Paths) -> None:
    record = check_freeze(paths, "m1", dirty=[], code_changes=[], inputs=INPUTS)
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
        check_freeze(paths, "m1", inputs=INPUTS, **{**base, **kwargs})


def test_a_different_split_is_refused(paths: Paths) -> None:
    paths.split.write_text(json.dumps({"checksum": "different"}))
    with pytest.raises(FreezeError, match="split"):
        check_freeze(paths, "m1", dirty=[], code_changes=[], inputs=INPUTS)


def test_a_changed_prompt_is_refused(paths: Paths, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(scoring, "PROMPT_INSTRUCTION", scoring.PROMPT_INSTRUCTION + " Quickly.")
    with pytest.raises(FreezeError, match="prompt"):
        check_freeze(paths, "m1", dirty=[], code_changes=[], inputs=INPUTS)


def test_a_changed_system_prompt_is_refused(paths: Paths, monkeypatch: pytest.MonkeyPatch) -> None:
    import benchmarks.vmme.state as state
    monkeypatch.setattr(state, "SYSTEM_PROMPT", SYSTEM_PROMPT + " Be fast.")
    with pytest.raises(FreezeError, match="system prompt"):
        check_freeze(paths, "m1", dirty=[], code_changes=[], inputs=INPUTS)


def test_a_different_model_is_refused(paths: Paths) -> None:
    with pytest.raises(FreezeError, match="model"):
        check_freeze(paths, "m2", dirty=[], code_changes=[], inputs=INPUTS)


def test_no_freeze_record_is_refused(paths: Paths) -> None:
    paths.freeze.unlink()
    with pytest.raises(FreezeError, match="freeze"):
        check_freeze(paths, "m1", dirty=[], code_changes=[], inputs=INPUTS)


def test_split_checksum_reads_the_stored_value(paths: Paths) -> None:
    assert split_checksum(paths.split) == "abc"


@pytest.mark.parametrize(("key", "value", "needle"), [
    ("selection_sha256", "tampered", "selection"),
    ("published_sha256", "tampered", "published"),
    ("prepared_sha256", "tampered", "prepared"),
    ("effort", "high", "effort"),
    ("timeout_s", "60", "timeout"),
    ("whisper_model", "tiny", "whisper"),
    ("claude_version", "2.0", "claude"),
])
def test_every_pinned_input_is_checked(paths: Paths, key: str, value: str, needle: str) -> None:
    with pytest.raises(FreezeError, match=needle):
        check_freeze(paths, "m1", dirty=[], code_changes=[], inputs={**INPUTS, key: value})


def test_current_inputs_hash_the_files_and_the_prepared_manifest(tmp_path: Path) -> None:
    from benchmarks.vmme.prepare import Prepared
    from benchmarks.vmme.state import current_inputs
    paths = Paths(tmp_path / "res", tmp_path / "work", tmp_path / "pub.json")
    paths.results.mkdir()
    paths.selection.write_text("{}")
    paths.published.write_text("[]")
    prepared = {"a": Prepared("a", Path("/v"), Path("/c"), 8, 6, Path("/f"), (), (), Path("/t"),
                              3.0, "none", 300.0, "vid1")}
    one = current_inputs(paths, prepared, effort="", timeout_s=900, whisper_model="small",
                         claude_version="1.0")
    assert one["selection_sha256"] != one["published_sha256"]
    paths.selection.write_text('{"edited": true}')
    two = current_inputs(paths, prepared, effort="", timeout_s=900, whisper_model="small",
                         claude_version="1.0")
    assert two["selection_sha256"] != one["selection_sha256"]
    changed = {"a": Prepared("a", Path("/v"), Path("/c"), 9, 6, Path("/f"), (), (), Path("/t"),
                             3.0, "none", 300.0, "vid1")}  # K changed after a re-prepare
    three = current_inputs(paths, changed, effort="", timeout_s=900, whisper_model="small",
                           claude_version="1.0")
    assert three["prepared_sha256"] != two["prepared_sha256"]
    # timings are not part of the manifest: they legitimately differ between machines
    timed = {"a": Prepared("a", Path("/v"), Path("/c"), 8, 6, Path("/f"), (), (), Path("/t"),
                           99.0, "none", 300.0, "vid1")}
    assert current_inputs(paths, timed, effort="", timeout_s=900, whisper_model="small",
                          claude_version="1.0")["prepared_sha256"] == two["prepared_sha256"]


def test_history_budget_is_the_frozen_hours_minus_time_already_used(tmp_path: Path) -> None:
    from benchmarks.vmme.state import append_history, load_history, remaining_seconds
    path = tmp_path / "run_history.jsonl"
    assert load_history(path) == [] and remaining_seconds(5.0, []) == 5 * 3600
    append_history(path, {"elapsed_s": 3600.0, "stopped_reason": "interrupted"})
    append_history(path, {"elapsed_s": 1800.0, "stopped_reason": "wall_clock"})
    history = load_history(path)
    assert len(history) == 2 and all("started" in h for h in history)
    assert remaining_seconds(5.0, history) == 5 * 3600 - 5400
    assert remaining_seconds(1.0, history) == 0.0


def _inputs(paths: Paths, variant: str = "watch") -> dict[str, str]:
    from benchmarks.vmme.state import current_inputs
    return current_inputs(paths, {}, effort="", timeout_s=900, whisper_model="small",
                          claude_version="1", variant=variant)


def test_the_evidence_variant_is_pinned_and_the_default_is_not_recorded(tmp_path: Path) -> None:
    paths = Paths(tmp_path / "r", tmp_path / "w", tmp_path / "published.json")
    paths.results.mkdir()
    paths.selection.write_text("{}")
    plain = _inputs(paths)
    evidence = _inputs(paths, "evidence")
    assert "video_lens_variant" not in plain  # older freezes stay valid
    assert evidence["video_lens_variant"] == "evidence"
    assert _inputs(paths, "watch") == plain


def test_check_freeze_uses_the_frozen_variant_for_the_prompt_hash(tmp_path: Path) -> None:
    paths = Paths(tmp_path / "r", tmp_path / "w", tmp_path / "published.json")
    paths.results.mkdir()
    paths.selection.write_text("{}")
    paths.split.write_text(json.dumps({"checksum": "abc"}))
    inputs = _inputs(paths, "evidence")
    freeze = make_freeze(head="deadbeef", split_sum="abc", model="m1", schedule_seed=5,
                         max_hours=1.0, inputs=inputs)
    paths.freeze.write_text(json.dumps(freeze))
    assert check_freeze(paths, "m1", dirty=[], code_changes=[], inputs=inputs)["prompt_hash"] \
        == freeze["prompt_hash"]
    watch_inputs = _inputs(paths)
    with pytest.raises(FreezeError, match="video_lens_variant"):
        check_freeze(paths, "m1", dirty=[], code_changes=[], inputs=watch_inputs)
