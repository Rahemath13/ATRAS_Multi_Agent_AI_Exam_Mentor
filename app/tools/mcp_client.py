"""MCP STDIO client for discovering and invoking tools on the ATRAS FastMCP server."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import threading
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from app.config import BASE_DIR, get_settings

logger = logging.getLogger(__name__)

MCP_SERVER_SCRIPT = Path(BASE_DIR) / "mcp_server" / "server.py"


def _build_server_params() -> StdioServerParameters:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    return StdioServerParameters(
        command=sys.executable,
        args=[str(MCP_SERVER_SCRIPT)],
        env=env,
        cwd=str(BASE_DIR),
    )


def _extract_tool_payload(call_result: Any) -> dict[str, Any]:
    """Normalize FastMCP/MCP CallToolResult content into a Python dictionary."""
    structured = getattr(call_result, "structuredContent", None)
    if isinstance(structured, dict):
        return structured

    content = getattr(call_result, "content", None) or []
    text_parts: list[str] = []
    for item in content:
        text = getattr(item, "text", None)
        if isinstance(text, str):
            text_parts.append(text)

    combined = "\n".join(text_parts).strip()
    if combined:
        try:
            parsed = json.loads(combined)
            if isinstance(parsed, dict):
                return parsed
            return {"result": parsed}
        except json.JSONDecodeError:
            return {"raw_text": combined}

    return {"result": None}


async def discover_mcp_tools_async(timeout_seconds: int | None = None) -> list[dict[str, Any]]:
    """Connect to the FastMCP STDIO server and list all exposed tools."""
    cfg = get_settings()
    timeout = timeout_seconds or cfg.mcp_timeout_seconds
    params = _build_server_params()

    async def _discover() -> list[dict[str, Any]]:
        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                response = await session.list_tools()
                return [
                    {
                        "name": tool.name,
                        "description": tool.description or "",
                        "input_schema": getattr(tool, "inputSchema", {}) or {},
                    }
                    for tool in response.tools
                ]

    return await asyncio.wait_for(_discover(), timeout=timeout)


async def invoke_mcp_tool_async(
    tool_name: str,
    arguments: dict[str, Any],
    timeout_seconds: int | None = None,
) -> dict[str, Any]:
    """Connect to the FastMCP STDIO server and invoke a single validated tool."""
    cfg = get_settings()
    timeout = timeout_seconds or cfg.mcp_timeout_seconds
    params = _build_server_params()

    async def _invoke() -> dict[str, Any]:
        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                available = await session.list_tools()
                tool_names = {t.name for t in available.tools}
                if tool_name not in tool_names:
                    raise ValueError(
                        f"MCP tool '{tool_name}' not found. Available: {sorted(tool_names)}"
                    )
                result = await session.call_tool(tool_name, arguments=arguments)
                payload = _extract_tool_payload(result)
                return {
                    "tool_name": tool_name,
                    "is_error": bool(getattr(result, "isError", False)),
                    "payload": payload,
                }

    return await asyncio.wait_for(_invoke(), timeout=timeout)


def _run_coro_sync(coro):
    """Run an async coroutine safely from sync code (even if an event loop is running)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    outcome: dict[str, Any] = {}

    def _runner() -> None:
        try:
            outcome["value"] = asyncio.run(coro)
        except Exception as exc:
            outcome["error"] = exc

    thread = threading.Thread(target=_runner, daemon=True)
    thread.start()
    thread.join()
    if "error" in outcome:
        raise outcome["error"]
    return outcome.get("value")


def discover_mcp_tools(timeout_seconds: int | None = None) -> list[dict[str, Any]]:
    """Synchronous wrapper for MCP tool discovery."""
    return _run_coro_sync(discover_mcp_tools_async(timeout_seconds=timeout_seconds))


def invoke_mcp_tool(
    tool_name: str,
    arguments: dict[str, Any],
    timeout_seconds: int | None = None,
) -> dict[str, Any]:
    """Synchronous wrapper for MCP tool invocation."""
    return _run_coro_sync(
        invoke_mcp_tool_async(
            tool_name=tool_name,
            arguments=arguments,
            timeout_seconds=timeout_seconds,
        )
    )

