"""Tests for the safe subprocess helper."""
from __future__ import annotations

import pytest

from video_lens.errors import ExtractionFailed, ToolMissing, ToolTimeout
from video_lens.proc import find_tool, run_cmd


def test_run_cmd_timeout_raises_tool_timeout() -> None:
    with pytest.raises(ToolTimeout):
        run_cmd(["sleep", "5"], timeout=0.2)


def test_run_cmd_missing_tool_raises_tool_missing() -> None:
    with pytest.raises(ToolMissing):
        run_cmd(["definitely-not-a-real-tool-xyz"], timeout=2)


def test_run_cmd_never_uses_shell() -> None:
    result = run_cmd(["echo", "; echo hacked"], timeout=5)
    assert result.stdout.strip() == "; echo hacked"
    assert result.returncode == 0


def test_run_cmd_nonzero_raises_unless_check_false() -> None:
    with pytest.raises(ExtractionFailed):
        run_cmd(["ls", "/definitely/not/here"], timeout=5)
    result = run_cmd(["ls", "/definitely/not/here"], timeout=5, check=False)
    assert result.returncode != 0
    assert result.stderr


def test_find_tool_returns_path_or_raises_with_hint() -> None:
    assert find_tool("ls").endswith("ls")
    with pytest.raises(ToolMissing) as info:
        find_tool("definitely-not-a-real-tool-xyz")
    assert info.value.hint
