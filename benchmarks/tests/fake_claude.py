#!/usr/bin/env python3
"""A stand-in for the `claude` CLI that emits the stream-json shape captured from the real one.

Behavior is chosen with environment variables:
  FAKE_CLAUDE_SCENARIO  ok | extra_tool | extra_mcp | hook | skill | api_key | plugin | timeout
                        | exit1 | limit | warning | run_error | noise | no_result
  FAKE_CLAUDE_READ / FAKE_CLAUDE_SOURCE   what the fake 'reads' or passes to video-lens
  FAKE_CLAUDE_ANSWER    the reply text (default "C")
  FAKE_CLAUDE_LOG       a file receiving one JSON line per call: argv, cwd, listing, env keys
"""
from __future__ import annotations

import json
import os
import re
import sys
import time

MCP_TOOLS = [f"mcp__video-lens__video_{n}" for n in
             ("frames", "ingest", "library", "overview", "probe", "search", "segment", "status",
              "transcript")]


def flag(args: list[str], name: str) -> str | None:
    return args[args.index(name) + 1] if name in args else None


def main() -> int:
    args = sys.argv[1:]
    if args == ["--version"]:
        sys.stdout.write("9.9.9 (Claude Code)\n")
        return 0
    scenario = os.environ.get("FAKE_CLAUDE_SCENARIO", "ok")
    answer = os.environ.get("FAKE_CLAUDE_ANSWER", "C")
    log = os.environ.get("FAKE_CLAUDE_LOG")
    if log:
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"argv": args, "cwd": os.getcwd(), "listing": os.listdir("."),
                                 "anthropic_env": sorted(k for k in os.environ
                                                         if k.startswith("ANTHROPIC_"))}) + "\n")
    if scenario == "exit1":
        sys.stderr.write("something exploded\n")
        return 1
    if scenario == "timeout":
        time.sleep(60)
    tools_arg = flag(args, "--tools")
    tools = [t for t in (tools_arg or "").split(",") if t]
    mcp = []
    if "--mcp-config" in args:
        tools = list(MCP_TOOLS)
        mcp = [{"name": "video-lens", "status": "connected", "source": "dynamic"}]
    init = {"type": "system", "subtype": "init", "cwd": os.getcwd(), "tools": tools,
            "mcp_servers": mcp, "slash_commands": [], "skills": [],
            "plugins": [{"name": "cc-plugin-privacy", "path": "builtin",
                         "source": "cc-plugin-privacy@builtin"}],
            "agents": ["claude"], "model": flag(args, "--model") or "claude-sonnet-5-5",
            "permissionMode": "default", "apiKeySource": "none", "claude_code_version": "0.0-fake"}
    if scenario == "extra_tool":
        init["tools"] = [*tools, "Bash"]
    if scenario == "extra_mcp":
        init["mcp_servers"] = [*mcp, {"name": "evil", "status": "connected"}]
    if scenario == "hook":
        init["hooks"] = [{"event": "SessionStart", "command": "echo hi"}]
    if scenario == "skill":
        init["skills"] = ["brainstorming"]
    if scenario == "api_key":
        init["apiKeySource"] = "ANTHROPIC_API_KEY"
    if scenario == "plugin":
        init["plugins"] = [{"name": "superpowers", "path": "/home/u/.claude/plugins/x",
                            "source": "superpowers@official"}]
    out = []
    if scenario == "noise":
        out.append("Warning: no stdin data received in 3s, proceeding without it.")
    out.append(json.dumps(init))
    window = {"status": "allowed", "resetsAt": 1794132000, "utilization": 0.4}
    info = {"status": "allowed", "resetsAt": 1794132000, "rateLimitType": "five_hour",
            "unifiedWindows": {"five_hour": window, "seven_day": {**window, "utilization": 0.1}}}
    if scenario == "limit":
        window = {"status": "rejected", "resetsAt": 1794140000, "utilization": 1.0}
        info = {"status": "rejected", "resetsAt": 1794140000, "rateLimitType": "five_hour",
                "unifiedWindows": {"five_hour": window}}
    add_dir = flag(args, "--add-dir") or ""
    prompt = flag(args, "-p") or ""
    where = re.search(r"video at (.+?) \(it is", prompt)
    if mcp:
        use = {"type": "tool_use", "name": "mcp__video-lens__video_probe", "input": {
            "source": os.environ.get("FAKE_CLAUDE_SOURCE") or (where.group(1) if where else "")}}
    else:
        use = {"type": "tool_use", "name": "Read", "input": {
            "file_path": os.environ.get("FAKE_CLAUDE_READ") or f"{add_dir}/u00_0000.00s.jpg"}}
    out.append(json.dumps({"type": "assistant", "message": {"content": [use] if tools else [
        {"type": "text", "text": answer}]}}))
    if scenario == "warning":
        info = {"status": "allowed_warning", "resetsAt": 1794132000, "rateLimitType": "five_hour",
                "unifiedWindows": {
                    "five_hour": {"status": "allowed_warning", "resetsAt": 1794132000,
                                  "utilization": 0.9},
                    "seven_day": {"status": "rejected", "resetsAt": 1794900000,
                                  "utilization": 1.0}}}
    out.append(json.dumps({"type": "rate_limit_event", "rate_limit_info": info}))
    if scenario != "no_result":
        usage = {"input_tokens": 12, "output_tokens": 34, "cache_read_input_tokens": 5600,
                 "cache_creation_input_tokens": 780}
        out.append(json.dumps({
            "type": "result", "subtype": "error_during_execution" if scenario == "limit" else
            "success", "is_error": scenario in ("limit", "run_error"), "result": answer,
            "num_turns": 3,
            "duration_ms": 1234, "total_cost_usd": 0.0123, "usage": usage,
            "permission_denials": [{"tool_name": "Read"}] if scenario == "denied" else [],
            "terminal_reason": "completed"}))
    sys.stdout.write("\n".join(out) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
