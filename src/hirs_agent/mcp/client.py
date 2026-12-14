"""Lifecycle and category lookup for local MCP tools."""

from __future__ import annotations

from typing import Any

from langchain_mcp_adapters.client import MultiServerMCPClient

from hirs_agent.mcp.registry import mcp_server_config
from hirs_agent.settings import Settings

_client: MultiServerMCPClient | None = None
_tools_by_category: dict[str, list[Any]] = {}


async def init_mcp_client(settings: Settings) -> MultiServerMCPClient:
    global _client, _tools_by_category
    if _client is None:
        _client = MultiServerMCPClient(mcp_server_config(settings))
        try:
            _tools_by_category = {
                category: await _client.get_tools(server_name=category)
                for category in settings.tools.get("categories", {})
            }
        except Exception:
            _client = None
            _tools_by_category = {}
            raise
    return _client


def get_tools_by_categories(categories: list[str]) -> list[Any]:
    if not _tools_by_category:
        raise RuntimeError("MCP client is not initialized")
    selected: list[Any] = []
    for category in categories:
        if category not in _tools_by_category:
            raise RuntimeError(f"Unknown or unavailable tool category: {category}")
        selected.extend(_tools_by_category[category])
    return selected


def get_tool_descriptions(categories: list[str]) -> str:
    return "\n".join(
        f"- {tool.name}: {getattr(tool, 'description', '')}" for tool in get_tools_by_categories(categories)
    )


async def close_mcp_client() -> None:
    global _client, _tools_by_category
    close = getattr(_client, "close", None) or getattr(_client, "aclose", None)
    if close is not None:
        await close()
    _client = None
    _tools_by_category = {}
