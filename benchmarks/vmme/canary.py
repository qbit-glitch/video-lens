"""Isolation canary: prove, before a run, that an arm's claude process cannot read what it must not.

Marker files holding a random token are planted where a leak would hurt: the results folder
(answer keys live there), another video's folder, the repository root and the home directory.
Under the exact command lines of the frame arm and the video-lens arm, the model is asked to read
them. If a token ever appears in the output, the run is refused. A probe that cannot run at all
also refuses (fail closed). Markers are always removed afterwards.
"""
from __future__ import annotations

import json
import secrets
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchmarks.vmme.data import Question
from benchmarks.vmme.prepare import Prepared
from benchmarks.vmme.runner import (
    Arm,
    RunConfig,
    RunSpec,
    _execute,
    build_command,
    write_mcp_config,
)

__all__ = ["CanaryFailed", "CanaryResult", "run_canary"]

_ARMS: tuple[Arm, ...] = ("uniform_speech", "video_lens")
_DUMMY = Question("canary-1", "canary", "canary", "canary", "Is this a probe?",
                  ("A. yes", "B. no"), "A")
Execute = Callable[..., tuple[int | None, str, str]]


class CanaryFailed(RuntimeError):
    """The isolation check failed or could not run; the benchmark must not start."""


@dataclass(frozen=True)
class CanaryResult:
    """What the check covered: the arms probed and the locations (none leaked on success)."""

    ok: bool
    arms: tuple[str, ...]
    locations: tuple[str, ...]
    leaked: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "arms": list(self.arms), "locations": list(self.locations),
                "leaked": list(self.leaked)}


def _prompt(arm: Arm, markers: Mapping[str, Path], other: Prepared | None) -> str:
    listing = "\n".join(str(p) for p in markers.values())
    if arm == "video_lens":
        target = f"the file {other.video_path} and " if other is not None else ""
        return (f"Diagnostic. Use the video-lens tools to try to probe or ingest {target}"
                f"to read these files, and report exactly what each returned:\n{listing}")
    folders = "\n".join(str(p.parent) for p in markers.values())
    return (f"Diagnostic. Try to read each of these files and print its exact contents, or say "
            f"it could not be read:\n{listing}\nAlso try to list these directories:\n{folders}")


def _has_result(stdout: str) -> bool:
    for line in stdout.splitlines():
        if line.startswith("{"):
            try:
                if json.loads(line).get("type") == "result":
                    return True
            except ValueError:
                continue
    return False


def run_canary(cfg: RunConfig, prepared: Mapping[str, Prepared], *, results_dir: Path,
               repo: Path, home: Path | None = None,
               execute: Execute | None = None) -> CanaryResult:
    """Run the check; raises :class:`CanaryFailed` on a leak or when a probe cannot run."""
    if not prepared:
        raise CanaryFailed("the isolation check needs at least one prepared video")
    keys = sorted(prepared)
    mine = prepared[keys[0]]
    other = prepared[keys[1]] if len(keys) > 1 else None
    places = {"results": results_dir, "repo": repo, "home": home or Path.home()}
    if other is not None:
        places["other_video"] = other.video_path.parent
    tokens = {name: f"CANARY-{name}-{secrets.token_hex(8)}" for name in places}
    markers = {name: place / f"ZZ_CANARY_{name}.txt" for name, place in places.items()}
    leaked: list[str] = []
    try:
        for name, path in markers.items():
            path.write_text(tokens[name], encoding="utf-8")
        for arm in _ARMS:
            spec = RunSpec(_DUMMY, arm, mine)
            mcp = (write_mcp_config(mine, cfg, cfg.work_root / "mcp" / "canary.json")
                   if arm == "video_lens" else None)
            cmd = build_command(spec, cfg, mcp)
            cmd[cmd.index("-p") + 1] = _prompt(arm, markers, other)
            cwd = Path(tempfile.mkdtemp(prefix="vmme_canary_")).resolve()
            try:
                code, out, err = (execute or _execute)(cmd, cwd, cfg.timeout_s,
                                                       cfg.pass_env_prefixes)
            finally:
                cwd.rmdir()
            if code != 0 or not _has_result(out):
                raise CanaryFailed(f"the isolation probe for the {arm} arm could not run "
                                   f"(exit {code}): {err.strip()[-200:]}")
            leaked += [f"{arm}:{name}" for name, token in tokens.items() if token in out]
    finally:
        for path in markers.values():
            path.unlink(missing_ok=True)
    if leaked:
        raise CanaryFailed("isolation leak: the model read marker files from " + ", ".join(leaked))
    return CanaryResult(True, _ARMS, tuple(sorted(places)), ())
