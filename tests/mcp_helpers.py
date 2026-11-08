"""Helpers for driving the MCP server in-process from tests."""
from __future__ import annotations

import asyncio
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from mcp.client import Client
from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult, ImageContent, TextContent

MakeVideo = Callable[[str], Path]


class LazyClient:
    """Opens a fresh in-process connection per call; all state lives in the server."""

    def __init__(self, server: MCPServer) -> None:
        self.server = server

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> CallToolResult:
        async with Client(self.server) as connected:
            return await connected.call_tool(name, arguments)

    async def list_tools(self) -> Any:
        async with Client(self.server) as connected:
            return await connected.list_tools()

    async def instructions(self) -> str:
        async with Client(self.server) as connected:
            return connected.instructions or ""


def texts(result: CallToolResult) -> str:
    """All text blocks of a tool result, joined."""
    return "\n".join(c.text for c in result.content if isinstance(c, TextContent))


def images(result: CallToolResult) -> list[ImageContent]:
    """All image blocks of a tool result."""
    return [c for c in result.content if isinstance(c, ImageContent)]


async def call(client: Any, name: str, **args: Any) -> CallToolResult:
    """Call a tool, dropping arguments that are ``None``."""
    return await client.call_tool(name, {k: v for k, v in args.items() if v is not None})


async def ingest_and_wait(client: Any, source: str, timeout: float = 300.0,
                          **args: Any) -> CallToolResult:
    """Ingest and, if the first call returns a job id, poll video_status until it finishes."""
    result = await call(client, "video_ingest", source=source, wait_seconds=55, **args)
    match = re.search(r"job_id: (\w+)", texts(result))
    waited = 0.0
    while match and not result.is_error and "video_id:" not in texts(result) and waited < timeout:
        await asyncio.sleep(2.0)
        waited += 2.0
        result = await call(client, "video_status", job_id=match.group(1))
    return result
