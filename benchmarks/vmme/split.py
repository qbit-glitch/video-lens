"""The frozen, checksummed dev/test split of videos.

Dev videos may be used to tune video-lens and to run the pilot. Test videos are touched once,
after the code is frozen. The file carries a checksum so any later edit is detected.
"""
from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

__all__ = ["Split", "SplitFrozen", "SplitTampered", "load_split", "make_split", "write_split"]


class SplitFrozen(RuntimeError):
    """A split file already exists and must not be overwritten."""


class SplitTampered(RuntimeError):
    """A split file does not match its checksum."""


@dataclass(frozen=True)
class Split:
    """Video keys assigned to dev and test, plus how the videos were chosen."""

    seed: int
    dev: tuple[str, ...]
    test: tuple[str, ...]
    criteria: dict[str, object]


def make_split(selected: Sequence[str], seed: int, dev_fraction: float,
               criteria: Mapping[str, object]) -> Split:
    """Deterministic, disjoint split. Dev gets ``round(n * dev_fraction)`` videos."""
    keys = sorted(set(selected))
    # A seeded shuffle for reproducibility, not for security.
    shuffled = random.Random(seed).sample(keys, len(keys))  # noqa: S311
    n_dev = round(len(keys) * dev_fraction)
    if len(keys) >= 2:
        n_dev = min(max(n_dev, 1), len(keys) - 1)
    return Split(seed, tuple(sorted(shuffled[:n_dev])), tuple(sorted(shuffled[n_dev:])),
                 dict(criteria))


def _canonical(split: Split) -> str:
    body = {"seed": split.seed, "dev": list(split.dev), "test": list(split.test),
            "criteria": split.criteria}
    return json.dumps(body, sort_keys=True, separators=(",", ":"))


def write_split(split: Split, path: Path) -> str:
    """Write the split with its sha256 checksum and return the checksum."""
    if path.exists():
        raise SplitFrozen(f"{path} already exists; the split is frozen")
    checksum = hashlib.sha256(_canonical(split).encode()).hexdigest()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {**json.loads(_canonical(split)), "checksum": checksum}
    path.write_text(json.dumps(payload, indent=1, sort_keys=True), encoding="utf-8")
    return checksum


def load_split(path: Path) -> Split:
    """Read a split; raises :class:`SplitTampered` if the content no longer matches."""
    data = json.loads(path.read_text(encoding="utf-8"))
    split = Split(int(data["seed"]), tuple(data["dev"]), tuple(data["test"]),
                  dict(data["criteria"]))
    if hashlib.sha256(_canonical(split).encode()).hexdigest() != data.get("checksum"):
        raise SplitTampered(f"{path} does not match its checksum")
    return split
