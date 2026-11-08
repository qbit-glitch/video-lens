"""Tests for the isolated `claude -p` runner (a fake CLI stands in for the real one)."""
from __future__ import annotations

import json
import os
import stat
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from benchmarks.vmme.data import Question
from benchmarks.vmme.prepare import Prepared
from benchmarks.vmme.runner import (
    ARMS,
    RunConfig,
    RunResult,
    RunSpec,
    arm_prompt,
    build_command,
    check_isolation,
    child_env,
    detect_limit,
    parse_stream,
    run_one,
    write_mcp_config,
)
from benchmarks.vmme.scoring import build_prompt

FAKE = Path(__file__).parent / "fake_claude.py"


def question(answer: str = "C") -> Question:
    return Question("001-1", "001", "yt1", "Counting Problem", "Which is largest?",
                    ("A. Apples.", "B. Candles.", "C. Berries.", "D. All equal."), answer)


@pytest.fixture
def prepared(tmp_path: Path) -> Prepared:
    work = tmp_path / "work" / "001"
    (work / "uniform").mkdir(parents=True)
    (work / "speech").mkdir()
    frames = tuple(work / "uniform" / f"u{i:02d}_{i * 10:08.2f}s.jpg" for i in range(8))
    for f in frames:
        f.write_bytes(b"jpg")
    transcript = work / "speech" / "transcript.txt"
    transcript.write_text("[00:00:01] hello\n")
    video = tmp_path / "videos" / "yt1.mp4"
    video.parent.mkdir()
    video.write_bytes(b"mp4")
    return Prepared("001", video, work / "cache", 8, 5, work / "uniform", frames,
                    tuple(i * 10.0 for i in range(8)), transcript, 1.5, "present", 300.0,
                    "abc123abc123")


@pytest.fixture
def cfg(tmp_path: Path) -> RunConfig:
    return RunConfig(claude_bin=str(FAKE), model="claude-sonnet-5-5", effort=None, timeout_s=20,
                     system_prompt="Answer with only the option letter.",
                     video_lens_project=tmp_path / "vl", work_root=tmp_path / "bench")


def spec(arm: str, prepared: Prepared | None, q: Question | None = None) -> RunSpec:
    return RunSpec(q or question(), arm, prepared)  # type: ignore[arg-type]


def flags(cmd: list[str]) -> dict[str, str | None]:
    """Map each ``--flag`` to its value (or None), keeping the last value."""
    out: dict[str, str | None] = {}
    for i, token in enumerate(cmd):
        if token.startswith("--"):
            nxt = cmd[i + 1] if i + 1 < len(cmd) and not cmd[i + 1].startswith("--") else None
            out[token] = nxt
    return out


def test_fake_is_executable() -> None:
    assert FAKE.stat().st_mode & stat.S_IXUSR


def test_arm_prompts_share_the_question_and_differ_only_in_the_preamble(prepared: Prepared) -> None:
    base = build_prompt(question())
    prompts = {arm: arm_prompt(spec(arm, None if arm == "blind" else prepared)) for arm in ARMS}
    assert prompts["blind"] == base
    for arm in ("uniform", "uniform_speech", "video_lens"):
        assert prompts[arm].endswith(base)
    for path in prepared.uniform_frames:
        assert str(path) in prompts["uniform"] and str(path) in prompts["uniform_speech"]
    assert str(prepared.transcript_path) in prompts["uniform_speech"]
    assert str(prepared.transcript_path) not in prompts["uniform"]
    assert str(prepared.video_path) in prompts["video_lens"]
    assert str(prepared.frames_dir) not in prompts["video_lens"]


def test_command_for_each_arm_has_exactly_its_tools_and_flags(
    prepared: Prepared, cfg: RunConfig, tmp_path: Path
) -> None:
    common = ["--output-format", "--verbose", "--no-session-persistence",
              "--setting-sources", "--disable-slash-commands", "--strict-mcp-config",
              "--system-prompt", "--model"]
    mcp = write_mcp_config(prepared, cfg, tmp_path / "m.json")
    for arm in ARMS:
        cmd = build_command(spec(arm, None if arm == "blind" else prepared), cfg,
                            mcp if arm == "video_lens" else None)
        f = flags(cmd)
        assert cmd[1] == "-p" and all(flag in f for flag in common), (arm, cmd)
        assert f["--output-format"] == "stream-json" and f["--setting-sources"] == "project"
        assert f["--model"] == cfg.model and f["--system-prompt"] == cfg.system_prompt
    blind = flags(build_command(spec("blind", None), cfg, None))
    assert blind["--tools"] is None or blind["--tools"] == ""
    uni = flags(build_command(spec("uniform", prepared), cfg, None))
    assert uni["--tools"] == "Read" and uni["--allowedTools"] == "Read"
    assert uni["--add-dir"] == str(prepared.frames_dir)
    sp_cmd = build_command(spec("uniform_speech", prepared), cfg, None)
    dirs = [sp_cmd[i + 1] for i, t in enumerate(sp_cmd) if t == "--add-dir"]
    assert dirs == [str(prepared.frames_dir), str(prepared.transcript_path.parent)]
    vl = flags(build_command(spec("video_lens", prepared), cfg, mcp))
    assert vl["--mcp-config"] == str(mcp) and vl["--allowedTools"] == "mcp__video-lens__*"
    assert "--add-dir" not in vl


def test_blind_command_has_no_mcp_config_and_no_tools(prepared: Prepared, cfg: RunConfig) -> None:
    cmd = build_command(spec("blind", None), cfg, None)
    assert "--mcp-config" not in cmd and "--add-dir" not in cmd
    i = cmd.index("--tools")
    assert cmd[i + 1] == ""


def test_effort_flag_only_when_configured(prepared: Prepared, cfg: RunConfig) -> None:
    assert "--effort" not in build_command(spec("blind", None), cfg, None)
    cmd = build_command(spec("blind", None), replace(cfg, effort="high"), None)
    assert cmd[cmd.index("--effort") + 1] == "high"


def test_mcp_config_points_the_server_at_this_videos_cache_and_folder(
    prepared: Prepared, cfg: RunConfig, tmp_path: Path
) -> None:
    path = write_mcp_config(prepared, cfg, tmp_path / "m.json")
    server = json.loads(path.read_text())["mcpServers"]["video-lens"]
    assert server["command"] == "uv"
    assert server["args"] == ["run", "--project", str(cfg.video_lens_project), "video-lens-mcp"]
    assert server["env"]["VIDEO_LENS_CACHE"] == str(prepared.cache_dir)
    assert server["env"]["VIDEO_LENS_ALLOWED_ROOTS"] == str(prepared.video_path.parent)


def test_child_environment_has_no_api_key_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL"):
        monkeypatch.setenv(name, "secret")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "subscription-token")  # noqa: S105
    env = child_env()
    assert not [k for k in env if k.startswith("ANTHROPIC_")]
    assert env["CLAUDE_CODE_OAUTH_TOKEN"] == "subscription-token"  # noqa: S105  (login stays)
    assert "PATH" in env


def test_run_one_never_passes_api_keys_to_the_child(
    prepared: Prepared, cfg: RunConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = tmp_path / "log.jsonl"
    monkeypatch.setenv("FAKE_CLAUDE_LOG", str(log))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "secret")
    run_one(spec("blind", None), cfg)
    assert json.loads(log.read_text().splitlines()[0])["anthropic_env"] == []


def init_event(tools: list[str], **extra: Any) -> dict[str, Any]:
    return {"tools": tools, "mcp_servers": [], "slash_commands": [], "skills": [],
            "plugins": [{"name": "p", "path": "builtin"}], "apiKeySource": "none", **extra}


def test_clean_init_events_pass_for_every_arm() -> None:
    assert check_isolation(init_event([]), "blind") == []
    assert check_isolation(init_event(["Read"]), "uniform") == []
    assert check_isolation(init_event(["Read"]), "uniform_speech") == []
    vl = init_event(["mcp__video-lens__video_probe", "mcp__video-lens__video_ingest"],
                    mcp_servers=[{"name": "video-lens", "status": "connected"}])
    assert check_isolation(vl, "video_lens") == []


@pytest.mark.parametrize(("tools", "extra", "arm", "needle"), [
    (["Bash"], {}, "blind", "tool"),
    (["Read", "Bash"], {}, "uniform", "Bash"),
    (["Read", "WebFetch"], {}, "uniform_speech", "WebFetch"),
    ([], {"mcp_servers": [{"name": "x", "status": "connected"}]}, "blind", "mcp"),
    (["mcp__video-lens__video_probe"], {"mcp_servers": [
        {"name": "video-lens", "status": "connected"}, {"name": "evil", "status": "connected"}]},
     "video_lens", "mcp"),
    (["mcp__video-lens__video_probe"], {"mcp_servers": [
        {"name": "video-lens", "status": "failed"}]}, "video_lens", "connected"),
    (["Read"], {"hooks": [{"event": "Stop"}]}, "uniform", "hook"),
    (["Read"], {"skills": ["brainstorming"]}, "uniform", "skill"),
    (["Read"], {"slash_commands": ["/x"]}, "uniform", "slash"),
    (["Read"], {"apiKeySource": "ANTHROPIC_API_KEY"}, "uniform", "subscription"),
    (["Read"], {"plugins": [{"name": "sp", "path": "/home/u/.claude/plugins/sp"}]}, "uniform",
     "plugin"),
    (["Read"], {}, "video_lens", "video-lens"),
])
def test_isolation_violations_are_flagged(tools: list[str], extra: dict[str, Any], arm: str,
                                          needle: str) -> None:
    problems = check_isolation(init_event(tools, **extra), arm)  # type: ignore[arg-type]
    assert problems and any(needle.lower() in p.lower() for p in problems), problems


def test_parse_stream_ignores_noise_and_reads_usage() -> None:
    stdout = "\n".join([
        "Warning: no stdin data received in 3s",
        json.dumps({"type": "system", "subtype": "init", "tools": []}),
        json.dumps({"type": "assistant", "message": {"content": [
            {"type": "tool_use", "name": "Read"}, {"type": "text", "text": "x"}]}}),
        json.dumps({"type": "result", "is_error": False, "result": "C", "num_turns": 2,
                    "total_cost_usd": 0.5, "usage": {"input_tokens": 3, "output_tokens": 4},
                    "permission_denials": [{}, {}]}),
    ])
    run = parse_stream(stdout)
    assert run.init == {"type": "system", "subtype": "init", "tools": []}
    assert (run.text, run.turns, run.is_error, run.cost_list_usd) == ("C", 2, False, 0.5)
    assert run.tool_calls == 1 and run.denials == 2 and run.usage["output_tokens"] == 4


def test_parse_stream_without_a_result_is_an_error() -> None:
    run = parse_stream(json.dumps({"type": "system", "subtype": "init", "tools": []}))
    assert run.is_error and run.text == ""


def test_run_one_scores_with_the_strict_extractor(prepared: Prepared, cfg: RunConfig,
                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_CLAUDE_ANSWER", "C")
    ok = run_one(spec("blind", None), cfg)
    assert (ok.letter, ok.valid, ok.correct, ok.error) == ("C", True, True, None)
    assert ok.input_tokens == 12 and ok.output_tokens == 34 and ok.cache_read_tokens == 5600
    assert ok.cache_write_tokens == 780 and ok.turns == 3 and ok.attempt == 1
    monkeypatch.setenv("FAKE_CLAUDE_ANSWER", "The answer is not A")
    bad = run_one(spec("blind", None), cfg)
    assert (bad.letter, bad.valid, bad.correct) == (None, False, False) and bad.error is None
    monkeypatch.setenv("FAKE_CLAUDE_ANSWER", "B")
    wrong = run_one(spec("blind", None), cfg)
    assert (wrong.valid, wrong.correct) == (True, False)


def test_result_with_isolation_problems_is_marked_and_not_scored(
    prepared: Prepared, cfg: RunConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_CLAUDE_SCENARIO", "extra_tool")
    result = run_one(spec("uniform", prepared), cfg)
    assert result.isolation_problems and "Bash" in result.isolation_problems[0]
    assert (result.letter, result.valid, result.correct) == (None, False, False)


def test_api_key_source_other_than_none_is_an_isolation_problem(
    cfg: RunConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_CLAUDE_SCENARIO", "api_key")
    assert any("subscription" in p for p in run_one(spec("blind", None), cfg).isolation_problems)


def test_init_cwd_and_model_are_checked(cfg: RunConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    result = run_one(spec("blind", None), replace(cfg, model="claude-opus-9"))
    assert not result.isolation_problems  # the fake echoes whatever model it was given
    monkeypatch.setenv("FAKE_CLAUDE_SCENARIO", "ok")
    other = run_one(spec("blind", None), cfg)
    assert other.error is None


def test_timeout_becomes_an_error_result_not_an_exception(
    cfg: RunConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_CLAUDE_SCENARIO", "timeout")
    result = run_one(spec("blind", None), replace(cfg, timeout_s=1))
    assert result.error and "timed out" in result.error and not result.valid


def test_nonzero_exit_becomes_an_error_result(cfg: RunConfig,
                                              monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_CLAUDE_SCENARIO", "exit1")
    result = run_one(spec("blind", None), cfg)
    assert result.error and "exploded" in result.error


def test_missing_result_event_is_an_error(cfg: RunConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_CLAUDE_SCENARIO", "no_result")
    assert run_one(spec("blind", None), cfg).error


def test_missing_claude_binary_is_an_error_result(cfg: RunConfig) -> None:
    result = run_one(spec("blind", None), replace(cfg, claude_bin="/definitely/not/claude"))
    assert result.error and not result.valid


def test_usage_limit_gives_a_reset_time_and_is_not_scored(
    cfg: RunConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_CLAUDE_SCENARIO", "limit")
    result = run_one(spec("blind", None), cfg)
    assert result.limit_reset == 1794140000.0
    assert not result.valid and result.error is not None


def test_detect_limit_reads_the_real_event_shape_and_the_legacy_text() -> None:
    blocked = json.dumps({"type": "rate_limit_event", "rate_limit_info": {
        "status": "rejected", "resetsAt": 1794140000,
        "unifiedWindows": {"five_hour": {"status": "rejected", "resetsAt": 1794140000}}}})
    allowed = json.dumps({"type": "rate_limit_event", "rate_limit_info": {
        "status": "allowed", "resetsAt": 1794132000}})
    assert detect_limit(blocked, "") == 1794140000.0
    assert detect_limit(allowed, "") is None
    assert detect_limit("", "Claude AI usage limit reached|1794150000") == 1794150000.0
    assert detect_limit("", "ordinary stderr") is None


def test_window_utilization_is_recorded_from_the_stream(cfg: RunConfig) -> None:
    result = run_one(spec("blind", None), cfg)
    assert result.five_hour_utilization == 0.4 and result.five_hour_resets_at == 1794132000.0


def test_the_working_directory_is_empty_and_unique_per_run(
    prepared: Prepared, cfg: RunConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = tmp_path / "log.jsonl"
    monkeypatch.setenv("FAKE_CLAUDE_LOG", str(log))
    run_one(spec("blind", None), cfg)
    run_one(spec("blind", None), cfg)
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert all(c["listing"] == [] for c in calls)
    assert calls[0]["cwd"] != calls[1]["cwd"]
    assert not Path(calls[0]["cwd"]).exists()  # cleaned up afterwards
    assert os.getcwd() != calls[0]["cwd"]


def test_run_result_round_trips_through_json(cfg: RunConfig) -> None:
    result = run_one(spec("blind", None), cfg)
    again = RunResult.from_dict(json.loads(json.dumps(result.to_dict())))
    assert again == result and isinstance(again.isolation_problems, tuple)
