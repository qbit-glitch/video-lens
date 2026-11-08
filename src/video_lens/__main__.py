"""Command-line entry point: ``video-lens-mcp`` runs the MCP server over stdio."""
from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence

from video_lens import __version__
from video_lens.config import load_settings
from video_lens.doctor import format_report, run_doctor
from video_lens.errors import InvalidArgument
from video_lens.server import build_app

__all__ = ["main"]


def main(argv: Sequence[str] | None = None) -> None:
    """Run the server (stdout carries the protocol, so all logging goes to stderr)."""
    parser = argparse.ArgumentParser(
        prog="video-lens-mcp",
        description="MCP server that lets Claude understand any video.",
    )
    parser.add_argument("--version", action="store_true", help="print the version and exit")
    parser.add_argument("--doctor", action="store_true",
                        help="check ffmpeg, yt-dlp, speech models and the cache, then exit")
    args = parser.parse_args(argv)
    if args.version:
        sys.stdout.write(f"video-lens {__version__}\n")
        return
    logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        settings = load_settings()
    except InvalidArgument as exc:
        sys.stderr.write(f"video-lens: {exc}\n")
        raise SystemExit(2) from exc
    if args.doctor:
        checks = run_doctor(settings)
        sys.stdout.write(format_report(checks))
        if any(c.required and not c.ok for c in checks):
            raise SystemExit(1)
        return
    server, app = build_app(settings)
    try:
        server.run("stdio")
    finally:
        app.jobs.shutdown()


if __name__ == "__main__":
    main()
