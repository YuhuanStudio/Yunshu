from __future__ import annotations

"""MCP Client Manager — connects to external MCP tool servers.

Complements the MCP Server (yunshu_gateway/routers/mcp.py) by adding
a Client role: lets the LLM call external MCP tool servers (filesystem,
search, databases, etc.) during generation.

Architecture:
  MCPClientManager — manages connections to multiple MCP servers
  MCPServerConnection — single server connection with tool discovery

MCP client behavior:
- Load config from mcp.json or environment
- Discover tools from connected servers
- Convert MCP tools ↔ OpenAI function format
- Execute tool calls and return results to the LLM
"""

import asyncio
import contextlib
import json
import logging
import os
import signal
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import settings

logger = logging.getLogger(__name__)


_STDIO_LINE_LIMIT = (
    16 * 1024 * 1024
)  # asyncio's default 64 KiB breaks on one large tool result


_STOP_GRACE_S = 3.0  # after SIGTERM, before the server's process group is killed
_RETRY_S, _RETRY_MAX_S = 2.0, 300.0  # spacing of restarts of a dead stdio server


@dataclass
class MCPTool:
    name: str
    description: str
    input_schema: dict = field(default_factory=dict)
    server_id: str = ""


class MCPCallError(RuntimeError):
    """A tool call that got no usable answer (transport failure, timeout, JSON-RPC error)."""


@dataclass
class MCPServerConfig:
    server_id: str
    transport: str = "stdio"  # stdio, sse, streamable_http
    command: str = ""
    args: list[str] = field(default_factory=list)
    url: str = ""
    headers: dict = field(default_factory=dict)
    enabled: bool = True


class MCPServerConnection:
    """Represents a connection to a single MCP tool server.

    Manages tool discovery and execution for one server.
    """

    _next_id = 1  # Class-level monotonic ID counter for JSON-RPC requests

    def __init__(self, config: MCPServerConfig) -> None:
        self.config = config
        self.tools: list[MCPTool] = []
        self._connected = False
        self._process: asyncio.subprocess.Process | None = None
        self._http: Any = None  # the mcp_connection.McpConnection of an HTTP server
        # A single stdin/stdout pair is shared by every concurrent caller. Without
        # serialization, two coroutines interleave writes into stdin (corrupting the framed
        # JSON-RPC) and race readline() on stdout (one consumes the other's response → the
        # WRONG result returned to the wrong caller). Serialize each request/response round
        # trip; combined with id-matching this makes the transport concurrency-safe.
        self._stdio_lock = asyncio.Lock()
        # a stdio server that died (not one we disconnected): restarted by the next call, spaced apart
        self._down = False
        self._restart_lock = asyncio.Lock()
        self._retry_at = 0.0
        self._retry_s = _RETRY_S

    @property
    def is_connected(self) -> bool:
        process = self._process
        exited = process is not None and process.returncode is not None
        return self._connected and not exited

    async def connect(self) -> bool:
        if self.config.transport == "stdio":
            return await self._connect_stdio()
        elif self.config.transport in ("sse", "streamable_http"):
            return await self._connect_http()
        return False

    async def _connect_stdio(self) -> bool:
        """Connect to a stdio-based MCP server."""
        try:
            self._process = await asyncio.create_subprocess_exec(
                self.config.command,
                *self.config.args,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                # Never read, so a PIPE would block the server on its own logging once the OS buffer fills.
                stderr=asyncio.subprocess.DEVNULL,
                limit=_STDIO_LINE_LIMIT,
                start_new_session=True,  # so the whole tree can be ended
            )
            self._connected = True
            await self._initialize()
            await self._discover_tools()
            return True
        except Exception as e:
            logger.error(
                f"Failed to connect to MCP server {self.config.server_id}: {e}",
                exc_info=True,
            )
            await self.disconnect()  # the child must not outlive a failed connect
            return False

    async def _connect_http(self) -> bool:
        """Connect to an HTTP MCP server through the one protocol implementation (``mcp_connection``: streamable HTTP
        with the legacy SSE fallback, session id, size and time limits). Servers named in the operator's own
        configuration may be on this machine or the LAN, so private addresses are allowed."""
        from .mcp_connection import McpConnection, McpError

        if not self.config.url:
            return False
        conn = McpConnection(
            self.config.url, headers=dict(self.config.headers or {}), allow_private=True
        )
        try:
            await conn.connect()
            self._http = conn
            self._connected = True
            for t in await conn.list_tools():
                self.tools.append(
                    MCPTool(
                        name=t.name,
                        description=t.description,
                        input_schema=t.input_schema,
                        server_id=self.config.server_id,
                    )
                )
        except (McpError, OSError) as e:
            logger.error(
                "Failed to connect to MCP server %s: %s", self.config.server_id, e
            )
            await self.disconnect()
            return False
        logger.info(
            "Discovered %d tools from %s", len(self.tools), self.config.server_id
        )
        return True

    async def _initialize(self) -> None:
        """MCP spec: a client MUST send ``initialize`` (then the ``notifications/initialized``
        notification) before any other request. Previously we jumped straight to ``tools/list``,
        so a spec-conformant server rejected/ignored it → ``self.tools`` stayed empty → the tool
        never registered → every later ``call_tool`` raised KeyError and was silently treated as
        "not an MCP tool". Best-effort: a lenient server that didn't need it is unaffected."""
        try:
            await self._send_request(
                "initialize",
                {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "yunshu", "version": "1.0"},
                },
            )
            await self._send_notification("notifications/initialized", {})
        except Exception:
            logger.debug("MCP initialize handshake failed (continuing)", exc_info=True)

    async def _send_notification(self, method: str, params: dict) -> None:
        """Send a JSON-RPC notification (no id, no response expected)."""
        payload = (
            json.dumps({"jsonrpc": "2.0", "method": method, "params": params}) + "\n"
        )
        if self.config.transport == "stdio" and self._process and self._process.stdin:
            async with self._stdio_lock:
                self._process.stdin.write(payload.encode())
                await self._process.stdin.drain()

    async def _discover_tools(self) -> None:
        """Discover available tools from the server."""
        result = await self._send_request("tools/list", {})
        if result and "tools" in result:
            for tool_data in result["tools"]:
                self.tools.append(
                    MCPTool(
                        name=tool_data.get("name", ""),
                        description=tool_data.get("description", ""),
                        input_schema=tool_data.get("inputSchema", {}),
                        server_id=self.config.server_id,
                    )
                )
            logger.info(
                f"Discovered {len(self.tools)} tools from {self.config.server_id}"
            )

    async def call_tool(self, tool_name: str, arguments: dict) -> Any:
        """Execute a tool call on this server; the JSON-RPC ``result``. A failure is an ``MCPCallError``."""
        if self.config.transport == "stdio":
            await self._restart_if_down()
        if self._http is not None:
            from .mcp_connection import McpError

            try:
                return (await self._http.call_tool(tool_name, arguments)).raw
            except McpError as e:
                raise MCPCallError(
                    f"MCP server {self.config.server_id}: {e.message}"
                ) from e
        return await self._send_request(
            "tools/call", {"name": tool_name, "arguments": arguments}, strict=True
        )

    async def _restart_if_down(self) -> None:
        async with self._restart_lock:
            if not (self._down or (self._connected and not self.is_connected)):
                return
            now = asyncio.get_running_loop().time()
            if now < self._retry_at:
                self._failed(True, "the server stopped; it is restarted shortly")
            tools = list(self.tools)
            await self._stop()
            self.tools.clear()
            if await self._connect_stdio():
                self._down, self._retry_s = False, _RETRY_S
                return
            self.tools[:] = tools  # still offered: a later call tries again
            self._down = True
            self._retry_at = now + self._retry_s
            self._retry_s = min(self._retry_s * 2, _RETRY_MAX_S)
            self._failed(True, "the server stopped and could not be restarted")

    async def _lost(self) -> None:
        """The pipe to the server is gone or unusable."""
        await self._stop()
        self._down = True

    def _failed(self, strict: bool, reason: str) -> None:
        """A request that got no answer: ``None`` for the best-effort calls (initialize, tools/list), an error for a
        tool call, whose failure must not look like an empty result."""
        if strict:
            raise MCPCallError(f"MCP server {self.config.server_id}: {reason}")
        return None

    async def _send_request(
        self, method: str, params: dict, *, strict: bool = False
    ) -> Any:
        """Send a JSON-RPC request to a stdio server."""
        if self.config.transport == "stdio" and self._process:
            return await self._send_stdio(method, params, strict=strict)
        return self._failed(strict, "no connected transport")

    @classmethod
    def _next_request_id(cls) -> int:
        """Generate a unique monotonic ID for JSON-RPC requests."""
        req_id = cls._next_id
        cls._next_id += 1
        return req_id

    async def _send_stdio(
        self, method: str, params: dict, *, strict: bool = False
    ) -> Any:
        """Send request via stdio transport."""
        if not self._process or not self._process.stdin:
            return self._failed(strict, "not connected")
        req_id = self._next_request_id()
        request = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": method,
            "params": params,
        }
        msg = json.dumps(request) + "\n"
        # Serialize the whole write+read round trip on the shared pipe.
        async with self._stdio_lock:
            if not self._process or not self._process.stdin:
                return self._failed(strict, "not connected")
            try:
                self._process.stdin.write(msg.encode())
                await self._process.stdin.drain()
            except (OSError, RuntimeError):  # a dead child's closed pipe
                await self._lost()
                return self._failed(strict, "the server closed the connection")

            if self._process.stdout:
                # Read lines until we get the response whose id MATCHES our request
                # (skip notifications, and skip a stray response for a different id).
                deadline = asyncio.get_event_loop().time() + 30.0
                while True:
                    remaining = deadline - asyncio.get_event_loop().time()
                    if remaining <= 0:
                        logger.warning(
                            f"MCP stdio timeout waiting for response to {method}"
                        )
                        return self._failed(
                            strict, "timed out waiting for the response"
                        )
                    try:
                        response_line = await asyncio.wait_for(
                            self._process.stdout.readline(), timeout=remaining
                        )
                    except (ValueError, asyncio.LimitOverrunError):
                        # A line past the stream limit leaves the buffer undefined: the server is unusable.
                        logger.error(
                            "MCP stdio: response line over %d bytes", _STDIO_LINE_LIMIT
                        )
                        await self._lost()
                        return self._failed(strict, "response line over the size limit")
                    if not response_line:
                        await self._lost()
                        return self._failed(strict, "the server closed the connection")
                    try:
                        response = json.loads(response_line.decode())
                    except json.JSONDecodeError:
                        logger.debug("MCP stdio: skipping non-JSON line")
                        continue
                    # Skip notifications (no "id" field) — they're informational
                    if "id" not in response:
                        logger.debug(
                            f"MCP stdio: skipping notification: {response.get('method', '?')}"
                        )
                        continue
                    # Only accept the response for OUR request id — a mismatched
                    # id is a leftover/out-of-order frame; keep reading.
                    if response.get("id") != req_id:
                        logger.debug(
                            "MCP stdio: skipping response for id %r (want %r)",
                            response.get("id"),
                            req_id,
                        )
                        continue
                    # Check for error response
                    if "error" in response:
                        err = response["error"]
                        logger.error(
                            f"MCP server error: {err.get('code')} {err.get('message')}"
                        )
                        return self._failed(
                            strict,
                            f"JSON-RPC error {err.get('code')}: {err.get('message')}",
                        )
                    return response.get("result")
        return self._failed(strict, "no response")

    async def disconnect(self) -> None:
        self._down = False
        http, self._http = self._http, None
        if http is not None:
            await http.close()
        await self._stop()
        self.tools.clear()

    async def _stop(self) -> None:
        """End the stdio child and everything it started, in bounded time."""
        process, self._process = self._process, None
        self._connected = False
        if process is None:
            return
        try:
            with contextlib.suppress(ProcessLookupError):
                process.terminate()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(process.wait(), _STOP_GRACE_S)
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(process.pid, signal.SIGKILL)  # it, and what it left behind
            await asyncio.wait_for(process.wait(), _STOP_GRACE_S)
        except Exception:
            logger.warning("MCP server process did not end", exc_info=True)


_STDIO_LINE_LIMIT = (
    16 * 1024 * 1024
)  # asyncio's default 64 KiB breaks on one large tool result


class MCPClientManager:
    """Manages connections to multiple MCP tool servers.

    Provides:
    - Tool discovery from all connected servers
    - Tool call routing to the correct server
    - MCP tool → OpenAI function format conversion
    - Config loading from mcp.json or environment
    """

    def __init__(self) -> None:
        self._servers: dict[str, MCPServerConnection] = {}
        self._tool_index: dict[str, MCPServerConnection] = {}

    async def load_config(self, config_path: str | None = None) -> int:
        """Load MCP server configs from mcp.json or environment.

        Returns number of servers loaded.
        """
        configs = []

        # Try mcp.json file
        if config_path:
            path = Path(config_path)
            if path.exists():
                configs = self._parse_config_file(path)

        # YUNSHU_MCP_SERVERS=json_array
        if not configs:
            try:
                servers = settings.get("YUNSHU_MCP_SERVERS") or []
                for s in servers:
                    configs.append(
                        MCPServerConfig(
                            server_id=s.get("id") or s.get("name") or "",
                            transport=s.get("transport", "stdio"),
                            command=s.get("command", ""),
                            args=s.get("args", []),
                            url=s.get("url", ""),
                            headers=s.get("headers", {}),
                            enabled=s.get("enabled", True),
                        )
                    )
            except settings.SettingError:
                logger.error("Failed to parse YUNSHU_MCP_SERVERS")

        # Register and connect
        connected = 0
        for config in configs:
            if not config.enabled:
                continue
            conn = MCPServerConnection(config)
            if await conn.connect():
                self._servers[config.server_id] = conn
                for tool in conn.tools:
                    self._tool_index[tool.name] = conn
                connected += 1

        return connected

    def _parse_config_file(self, path: Path) -> list[MCPServerConfig]:
        try:
            with open(path) as f:
                data = json.load(f)
            configs = []
            servers = data.get("mcpServers") or data.get("servers") or []
            for sid, sdata in (
                servers.items() if isinstance(servers, dict) else enumerate(servers)
            ):
                if isinstance(sid, int):
                    sid = sdata.get("id", f"server-{sid}")
                configs.append(
                    MCPServerConfig(
                        server_id=sid,
                        transport=sdata.get("transport", "stdio"),
                        command=sdata.get("command", ""),
                        args=sdata.get("args", []),
                        url=sdata.get("url", ""),
                        headers=sdata.get("headers", {}),
                        enabled=sdata.get("enabled", True),
                    )
                )
            return configs
        except Exception as e:
            logger.error(
                f"Failed to parse MCP config from {path} (the file must be JSON; YAML is not supported): {e}",
                exc_info=True,
            )
            return []

    async def call_tool(self, tool_name: str, arguments: dict) -> Any:
        """Call a tool on the appropriate server."""
        conn = self._tool_index.get(tool_name)
        if conn is None:
            raise KeyError(f"Tool '{tool_name}' not found in any connected MCP server")
        return await conn.call_tool(tool_name, arguments)

    def get_tools_as_openai(self) -> list[dict]:
        """Get all tools in OpenAI function format."""
        result = []
        # per server: tool name -> its first tool (one pass, not a scan per name)
        first: dict[int, dict[str, Any]] = {}
        for tool_name, conn in self._tool_index.items():
            by_name = first.get(id(conn))
            if by_name is None:
                by_name = first[id(conn)] = {t.name: t for t in reversed(conn.tools)}
            tool = by_name.get(tool_name)
            if tool:
                result.append(
                    {
                        "type": "function",
                        "function": {
                            "name": tool.name,
                            "description": tool.description,
                            "parameters": tool.input_schema,
                        },
                    }
                )
        return result

    def list_tools(self) -> list[dict]:
        """List all discovered tools."""
        tools = []
        for conn in self._servers.values():
            for tool in conn.tools:
                tools.append(
                    {
                        "name": tool.name,
                        "description": tool.description,
                        "server_id": tool.server_id,
                        "input_schema": tool.input_schema,
                    }
                )
        return tools

    def get_stats(self) -> dict:
        return {
            "connected_servers": len(self._servers),
            "total_tools": len(self._tool_index),
            "servers": {
                sid: {
                    "connected": conn.is_connected,
                    "tools": len(conn.tools),
                }
                for sid, conn in self._servers.items()
            },
        }

    async def disconnect_all(self) -> None:
        await asyncio.gather(
            *(conn.disconnect() for conn in self._servers.values()),
            return_exceptions=True,
        )
        self._servers.clear()
        self._tool_index.clear()


# Singleton
_instance: MCPClientManager | None = None


def get_mcp_client_manager() -> MCPClientManager | None:
    return _instance


async def init_mcp_client(config_path: str | None = None) -> MCPClientManager:
    global _instance
    _instance = MCPClientManager()
    await _instance.load_config(config_path)
    return _instance
