"""Borrow the operator's MCP servers under the same authority in each wire adapter."""

from __future__ import annotations

from typing import TYPE_CHECKING

from yunshu_engine.mcp_client import (
    MCPServerConfig,
    MCPServerHandle,
    get_mcp_client_manager,
)
from yunshu_engine.mcp_connection import McpConnection, McpError

from ..security import outward

if TYPE_CHECKING:
    from .runtime import ServerToolRuntime


def borrow(rt: ServerToolRuntime, name: str, request) -> MCPServerHandle:
    from ..auth_guard import is_admin

    # Check before discovery: even a tool list may disclose the operator's account.
    if not outward.outward_allowed():
        raise McpError(outward.REFUSED, status=403)
    if request is None or not is_admin(request):
        raise McpError(
            "Configured MCP servers require an API key with admin rights.", status=403
        )
    manager = get_mcp_client_manager()
    server = manager.server(name) if manager is not None else None
    if server is None:
        raise McpError(f"No configured MCP server has the name {name!r}.", status=400)
    return rt.mcp_borrow(name, server)


def approval_notice(name: str) -> str:
    return (
        f"MCP server {name}: tools requiring approval were not offered. "
        "Use the Responses API to request and answer tool approval."
    )


async def connect(
    rt: ServerToolRuntime,
    name: str,
    url: str,
    request,
    *,
    authorization=None,
    headers=None,
) -> tuple[McpConnection | MCPServerHandle, MCPServerConfig | None]:
    if url:
        return await rt.mcp_connect(
            name, url, authorization=authorization, headers=headers
        ), None
    server = borrow(rt, name, request)
    return server, server.config
