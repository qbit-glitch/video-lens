"""Tests for the frozen dev/test split."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmarks.vmme.split import SplitFrozen, SplitTampered, load_split, make_split, write_split

KEYS = [f"{i:03d}" for i in range(40)]


def test_same_seed_same_split_and_disjoint() -> None:
    a = make_split(KEYS, seed=7, dev_fraction=0.25, criteria={"range": [270, 330]})
    b = make_split(list(reversed(KEYS)), seed=7, dev_fraction=0.25, criteria={"range": [270, 330]})
    assert a == b
    assert not set(a.dev) & set(a.test)
    assert set(a.dev) | set(a.test) == set(KEYS)
    assert len(a.dev) == 10 and list(a.dev) == sorted(a.dev) and list(a.test) == sorted(a.test)
    assert make_split(KEYS, 8, 0.25, {}).dev != a.dev


def test_dev_fraction_bounds_for_tiny_inputs() -> None:
    two = make_split(["a", "b"], 1, 0.0, {})
    assert (len(two.dev), len(two.test)) == (1, 1)
    two = make_split(["a", "b"], 1, 1.0, {})
    assert (len(two.dev), len(two.test)) == (1, 1)
    one = make_split(["a"], 1, 0.5, {})
    assert len(one.dev) + len(one.test) == 1


def test_write_returns_checksum_and_refuses_to_overwrite(tmp_path: Path) -> None:
    split = make_split(KEYS, 1, 0.25, {})
    path = tmp_path / "split.json"
    checksum = write_split(split, path)
    assert len(checksum) == 64
    with pytest.raises(SplitFrozen):
        write_split(split, path)
    assert load_split(path) == split


def test_editing_the_file_by_hand_is_detected(tmp_path: Path) -> None:
    path = tmp_path / "split.json"
    write_split(make_split(KEYS, 1, 0.25, {}), path)
    data = json.loads(path.read_text())
    data["test"][0], data["dev"][0] = data["dev"][0], data["test"][0]
    path.write_text(json.dumps(data))
    with pytest.raises(SplitTampered):
        load_split(path)


def test_round_trip_preserves_criteria(tmp_path: Path) -> None:
    criteria = {"range": [270.0, 330.0], "class": "medium", "note": "x"}
    path = tmp_path / "s.json"
    write_split(make_split(KEYS, 3, 0.2, criteria), path)
    assert load_split(path).criteria == criteria
