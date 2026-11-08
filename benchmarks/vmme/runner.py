"""Run one (question, arm) through an isolated ``claude -p`` call on the subscription.

Every run gets an empty temporary working directory, only the tools its arm allows, no hooks,
skills, plugins or foreign MCP servers, and no API key. The init event the CLI reports is
checked against the arm's specification; a run that differs is rejected (and re-run later).
Shapes of the stream and the rate-limit event were captured from the real CLI (2.1.x).
"""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
import signal
import subprocess  # noqa: S404
import tempfile
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from benchmarks.vmme.data import Question
from benchmarks.vmme.prepare import Prepared
from benchmarks.vmme.scoring import build_prompt, score

__all__ = ["ARMS", "Arm", "ParsedRun", "RunConfig", "RunResult", "RunSpec", "arm_prompt",
           "build_command", "check_isolation", "child_env", "detect_limit", "parse_stream",
           "run_one", "write_mcp_config"]

logger = logging.getLogger(__name__)

Arm = Literal["blind", "uniform", "uniform_speech", "video_lens"]
ARMS: tuple[Arm, ...] = ("blind", "uniform", "uniform_speech", "video_lens")
_MCP_PREFIX = "mcp__video-lens__"
_STDERR_TAIL = 400
_LEGACY_LIMIT = re.compile(r"limit reached\|(\d{9,11})")


@dataclass(frozen=True)
class RunConfig:
    """Settings shared by every run."""

    claude_bin: str
    model: str
    effort: str | None
    timeout_s: int
    system_prompt: str
    video_lens_project: Path
    work_root: Path


@dataclass(frozen=True)
class RunSpec:
    """One thing to run: a question under an arm (``prepared`` is None for ``blind``)."""

    question: Question
    arm: Arm
    prepared: Prepared | None


def arm_prompt(spec: RunSpec) -> str:
    """The prompt: a short, arm-specific preamble plus the identical question text."""
    base = build_prompt(spec.question)
    p = spec.prepared
    if spec.arm == "blind" or p is None:
        return base
    if spec.arm == "video_lens":
        pre = (f"Use the video-lens tools to watch the video at {p.video_path} (it is "
               f"{p.duration:.0f} seconds long). Start with video_probe and video_ingest, then "
               "video_overview, and look closer with video_segment or video_frames when the "
               "question needs detail.")
    else:
        files = "\n".join(str(f) for f in p.uniform_frames)
        pre = (f"A video of {p.duration:.0f} seconds has been sampled into {p.k} evenly spaced "
               "frames, in time order (the number in each file name is the time in seconds). "
               f"View them with the Read tool:\n{files}")
        if spec.arm == "uniform_speech":
            pre += (f"\nThe video's speech transcript is in {p.transcript_path}; read it too.")
    return f"{pre}\n\n{base}"


def write_mcp_config(prepared: Prepared, cfg: RunConfig, path: Path) -> Path:
    """MCP config starting ``video-lens`` against this video's cache, limited to its folder."""
    config = {"mcpServers": {"video-lens": {
        "command": "uv",
        "args": ["run", "--project", str(cfg.video_lens_project), "video-lens-mcp"],
        "env": {"VIDEO_LENS_CACHE": str(prepared.cache_dir),
                "VIDEO_LENS_ALLOWED_ROOTS": str(prepared.video_path.parent)},
    }}}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=1), encoding="utf-8")
    return path


def build_command(spec: RunSpec, cfg: RunConfig, mcp_config: Path | None) -> list[str]:
    """The ``claude`` command line for a run (flags verified against the real CLI 2.1.x)."""
    cmd = [cfg.claude_bin, "-p", arm_prompt(spec), "--output-format", "stream-json", "--verbose",
           "--no-session-persistence", "--setting-sources", "project",
           "--disable-slash-commands", "--strict-mcp-config", "--system-prompt",
           cfg.system_prompt, "--model", cfg.model]
    if cfg.effort:
        cmd += ["--effort", cfg.effort]
    p = spec.prepared
    if spec.arm == "blind" or p is None:
        cmd += ["--tools", ""]
    elif spec.arm == "video_lens":
        if mcp_config is None:
            raise ValueError("the video_lens arm needs an MCP config")
        cmd += ["--tools", "", "--mcp-config", str(mcp_config), "--allowedTools",
                f"{_MCP_PREFIX}*"]
    else:
        cmd += ["--tools", "Read", "--allowedTools", "Read", "--add-dir", str(p.frames_dir)]
        if spec.arm == "uniform_speech":
            cmd += ["--add-dir", str(p.transcript_path.parent)]
    return cmd


def child_env(parent: Mapping[str, str] | None = None) -> dict[str, str]:
    """The parent environment without any ``ANTHROPIC_*`` variable.

    The subscription login (for example ``CLAUDE_CODE_OAUTH_TOKEN`` or the stored credentials)
    is untouched; an API key can never be used by accident.
    """
    source = os.environ if parent is None else parent
    return {k: v for k, v in source.items() if not k.startswith("ANTHROPIC_")}


def check_isolation(init: Mapping[str, Any], arm: Arm) -> list[str]:
    """Differences between the run's init event and what the arm allows (empty = clean)."""
    problems: list[str] = []
    tools = [str(t) for t in init.get("tools", [])]
    if arm == "blind":
        extra = tools
    elif arm == "video_lens":
        extra = [t for t in tools if not t.startswith(_MCP_PREFIX)]
        if not any(t.startswith(_MCP_PREFIX) for t in tools):
            problems.append("no video-lens tools were loaded")
    else:
        extra = [t for t in tools if t != "Read"]
    if extra:
        problems.append(f"unexpected tools: {', '.join(extra)}")
    servers = init.get("mcp_servers", []) or []
    names = [str(s.get("name")) for s in servers]
    if arm == "video_lens":
        if names != ["video-lens"]:
            problems.append(f"mcp servers {names} (expected only video-lens)")
        elif servers[0].get("status") != "connected":
            problems.append("video-lens MCP server is not connected")
    elif servers:
        problems.append(f"unexpected mcp servers: {names}")
    if init.get("hooks"):
        problems.append("hooks are active")
    if init.get("skills"):
        problems.append(f"skills loaded: {init['skills']}")
    if init.get("slash_commands"):
        problems.append(f"slash commands loaded: {init['slash_commands']}")
    foreign = [str(p.get("name")) for p in init.get("plugins", []) or []
               if p.get("path") != "builtin"]
    if foreign:
        problems.append(f"non-builtin plugins loaded: {foreign}")
    if init.get("apiKeySource") not in (None, "none"):
        problems.append(f"not on the subscription: apiKeySource={init['apiKeySource']}")
    return problems


@dataclass(frozen=True)
class ParsedRun:
    """What the stream of one run contained."""

    init: dict[str, Any]
    text: str
    turns: int
    usage: dict[str, Any]
    is_error: bool
    cost_list_usd: float | None
    tool_calls: int
    denials: int
    five_hour_utilization: float | None
    five_hour_resets_at: float | None


def _events(stdout: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for line in stdout.splitlines():
        if line.startswith("{"):
            try:
                events.append(json.loads(line))
            except ValueError:
                logger.debug("skipping a malformed stream line")
    return events


def parse_stream(stdout: str) -> ParsedRun:
    """Parse ``--output-format stream-json`` output; non-JSON noise lines are ignored."""
    events = _events(stdout)
    init = next((e for e in events if e.get("type") == "system" and e.get("subtype") == "init"), {})
    result = next((e for e in reversed(events) if e.get("type") == "result"), None)
    calls = sum(1 for e in events if e.get("type") == "assistant"
                for block in e.get("message", {}).get("content", []) or []
                if isinstance(block, dict) and block.get("type") == "tool_use")
    util = resets = None
    for e in events:
        if e.get("type") == "rate_limit_event":
            window = (e.get("rate_limit_info", {}).get("unifiedWindows") or {}).get("five_hour", {})
            util = window.get("utilization", util)
            resets = window.get("resetsAt", resets)
    cost = result.get("total_cost_usd") if result else None
    return ParsedRun(
        init=init, text=str(result.get("result") or "") if result else "",
        turns=int(result.get("num_turns") or 0) if result else 0,
        usage=dict(result.get("usage") or {}) if result else {},
        is_error=True if result is None else bool(result.get("is_error")),
        cost_list_usd=float(cost) if isinstance(cost, (int, float)) else None,
        tool_calls=calls, denials=len(result.get("permission_denials") or []) if result else 0,
        five_hour_utilization=float(util) if util is not None else None,
        five_hour_resets_at=float(resets) if resets is not None else None,
    )


def detect_limit(stdout: str, stderr: str) -> float | None:
    """Epoch seconds when a subscription usage limit resets, or ``None`` if none was hit.

    Reads the CLI's ``rate_limit_event`` (any window with a status other than ``allowed``) and,
    as a fallback, the older ``... limit reached|<epoch>`` text.
    """
    for event in _events(stdout):
        if event.get("type") != "rate_limit_event":
            continue
        info = event.get("rate_limit_info", {})
        windows = [w for w in (info.get("unifiedWindows") or {}).values()
                   if w.get("status") not in (None, "allowed")]
        if info.get("status") not in (None, "allowed") or windows:
            times = [w["resetsAt"] for w in windows if "resetsAt" in w]
            if "resetsAt" in info and info.get("status") not in (None, "allowed"):
                times.append(info["resetsAt"])
            return float(max(times)) if times else time.time() + 600
    match = _LEGACY_LIMIT.search(stdout) or _LEGACY_LIMIT.search(stderr)
    return float(match.group(1)) if match else None


@dataclass(frozen=True)
class RunResult:
    """The outcome of one (question, arm) run."""

    question_id: str
    arm: str
    text: str
    letter: str | None
    valid: bool
    correct: bool
    turns: int
    seconds: float
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    cost_list_usd: float | None
    isolation_problems: tuple[str, ...]
    error: str | None
    limit_reset: float | None
    attempt: int
    finished_at: float
    tool_calls: int = 0
    denials: int = 0
    five_hour_utilization: float | None = None
    five_hour_resets_at: float | None = None

    def to_dict(self) -> dict[str, Any]:
        data = dict(self.__dict__)
        data["isolation_problems"] = list(self.isolation_problems)
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RunResult:
        values = dict(data)
        values["isolation_problems"] = tuple(values.get("isolation_problems", ()))
        return cls(**values)


def _execute(cmd: list[str], cwd: Path, timeout_s: int) -> tuple[int | None, str, str]:
    """Run in its own process group so a timeout also stops any MCP server it started."""
    proc = subprocess.Popen(  # noqa: S603
        cmd, cwd=cwd, env=child_env(), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True, errors="replace", start_new_session=True)
    try:
        out, err = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        out, err = proc.communicate()
        return None, out or "", err or ""
    return proc.returncode, out or "", err or ""


def run_one(spec: RunSpec, cfg: RunConfig, attempt: int = 1) -> RunResult:
    """Run the question under its arm; never raises for infrastructure problems."""
    began = time.monotonic()
    runs_dir = cfg.work_root / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    cwd = Path(tempfile.mkdtemp(prefix="run_", dir=runs_dir)).resolve()
    error: str | None = None
    parsed: ParsedRun | None = None
    limit: float | None = None
    try:
        mcp = None
        if spec.arm == "video_lens" and spec.prepared is not None:
            mcp = write_mcp_config(spec.prepared, cfg,
                                   cfg.work_root / "mcp" / f"{spec.question.question_id}.json")
        cmd = build_command(spec, cfg, mcp)
        try:
            code, out, err = _execute(cmd, cwd, cfg.timeout_s)
        except OSError as exc:
            code, out, err = -1, "", str(exc)
        limit = detect_limit(out, err)
        if code is None:
            error = f"timed out after {cfg.timeout_s}s"
        elif code != 0:
            error = f"claude exited with {code}: {err.strip()[-_STDERR_TAIL:]}"
        parsed = parse_stream(out) if code is not None else None
        if parsed is not None and error is None and parsed.is_error:
            error = ("usage limit reached" if limit else "the run ended in an error")
        if limit and error is None:
            error = "usage limit reached"
    finally:
        shutil.rmtree(cwd, ignore_errors=True)
    problems: list[str] = []
    if parsed is not None:
        problems = check_isolation(parsed.init, spec.arm)
        model = str(parsed.init.get("model", ""))
        if model and not model.startswith(cfg.model):
            problems.append(f"model {model!r} differs from {cfg.model!r}")
        if parsed.init.get("cwd") and Path(str(parsed.init["cwd"])).resolve() != cwd:
            problems.append("working directory differs from the empty run directory")
    usable = parsed is not None and error is None and not problems
    outcome = score(spec.question, parsed.text) if usable and parsed else None
    usage = parsed.usage if parsed else {}
    return RunResult(
        question_id=spec.question.question_id, arm=spec.arm,
        text=parsed.text if parsed else "",
        letter=outcome.letter if outcome else None, valid=bool(outcome and outcome.valid),
        correct=bool(outcome and outcome.correct), turns=parsed.turns if parsed else 0,
        seconds=time.monotonic() - began,
        input_tokens=int(usage.get("input_tokens") or 0),
        output_tokens=int(usage.get("output_tokens") or 0),
        cache_read_tokens=int(usage.get("cache_read_input_tokens") or 0),
        cache_write_tokens=int(usage.get("cache_creation_input_tokens") or 0),
        cost_list_usd=parsed.cost_list_usd if parsed else None,
        isolation_problems=tuple(problems), error=error, limit_reset=limit, attempt=attempt,
        finished_at=time.time(), tool_calls=parsed.tool_calls if parsed else 0,
        denials=parsed.denials if parsed else 0,
        five_hour_utilization=parsed.five_hour_utilization if parsed else None,
        five_hour_resets_at=parsed.five_hour_resets_at if parsed else None,
    )
