"""Safe subprocess helper: argv lists only, always a timeout, never a shell."""
from __future__ import annotations

import logging
import shutil
import subprocess  # noqa: S404
from collections.abc import Sequence
from dataclasses import dataclass

from video_lens.errors import ExtractionFailed, ToolMissing, ToolTimeout

__all__ = ["CmdResult", "find_tool", "run_cmd"]

logger = logging.getLogger(__name__)

_INSTALL_HINTS = {
    "ffmpeg": "Install ffmpeg (macOS: `brew install ffmpeg`, Debian/Ubuntu: `apt install ffmpeg`).",
    "ffprobe": "ffprobe ships with ffmpeg (macOS: `brew install ffmpeg`).",
}
_STDERR_TAIL = 1500


@dataclass(frozen=True)
class CmdResult:
    """Captured output of a finished process."""

    returncode: int
    stdout: str
    stderr: str


def find_tool(name: str) -> str:
    """Return the absolute path of ``name`` on PATH or raise :class:`ToolMissing`."""
    path = shutil.which(name)
    if path is None:
        raise ToolMissing(
            f"required tool not found: {name}",
            hint=_INSTALL_HINTS.get(name, f"Install `{name}` and make sure it is on PATH."),
        )
    return path


def run_cmd(cmd: Sequence[str], timeout: float, check: bool = True) -> CmdResult:
    """Run ``cmd`` (an argv list) and capture text output.

    Raises :class:`ToolMissing` if the executable is absent, :class:`ToolTimeout` after
    ``timeout`` seconds, and (when ``check``) :class:`ExtractionFailed` on a non-zero exit.
    """
    argv = list(cmd)
    logger.debug("run: %s", argv[:6])
    try:
        proc = subprocess.run(  # noqa: S603
            argv,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
            stdin=subprocess.DEVNULL,
            shell=False,
            check=False,
        )
    except FileNotFoundError as exc:
        name = argv[0] if argv else "?"
        raise ToolMissing(
            f"required tool not found: {name}",
            hint=_INSTALL_HINTS.get(name, f"Install `{name}` and make sure it is on PATH."),
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise ToolTimeout(
            f"{argv[0]} timed out after {timeout:.0f}s",
            hint="Try a shorter window, a lower effort level, or raise VIDEO_LENS_TOOL_TIMEOUT_S.",
        ) from exc
    result = CmdResult(proc.returncode, proc.stdout or "", proc.stderr or "")
    if check and result.returncode != 0:
        tail = result.stderr.strip()[-_STDERR_TAIL:]
        raise ExtractionFailed(f"{argv[0]} exited with {result.returncode}: {tail}")
    return result
