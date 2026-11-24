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
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import settings

logger = logging.getLogger(__name__)


_STDIO_LINE_LIMIT = (
    16 * 1024 * 1024
)  # asyncio's default 64 KiB breaks on one large tool result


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
        # A single stdin/stdout pair is shared by every concurrent caller. Without
        # serialization, two coroutines interleave writes into stdin (corrupting the framed
        # JSON-RPC) and race readline() on stdout (one consumes the other's response → the
        # WRONG result returned to the wrong caller). Serialize each request/response round
        # trip; combined with id-matching this makes the transport concurrency-safe.
        self._stdio_lock = asyncio.Lock()

    @property
    def is_connected(self) -> bool:
        return self._connected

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
        """Connect to an HTTP-based MCP server."""
        self._connected = True
        await self._initialize()
        await self._discover_tools()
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
        """Execute a tool call on this server."""
        return await self._send_request(
            "tools/call",
            {
                "name": tool_name,
                "arguments": arguments,
            },
            strict=True,
        )

    def _failed(self, strict: bool, reason: str) -> None:
        """A request that got no answer: ``None`` for the best-effort calls (initialize, tools/list), an error for a
        tool call, whose failure must not look like an empty result."""
        if strict:
            raise MCPCallError(f"MCP server {self.config.server_id}: {reason}")
        return None

    async def _send_request(
        self, method: str, params: dict, *, strict: bool = False
    ) -> Any:
        """Send a JSON-RPC request to the MCP server."""
        if self.config.transport == "stdio" and self._process:
            return await self._send_stdio(method, params, strict=strict)
        elif self.config.transport in ("sse", "streamable_http"):
            return await self._send_http(method, params, strict=strict)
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
            self._process.stdin.write(msg.encode())
            await self._process.stdin.drain()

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
                        await self.disconnect()
                        return self._failed(strict, "response line over the size limit")
                    if not response_line:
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

    async def _send_http(
        self, method: str, params: dict, *, strict: bool = False
    ) -> Any:
        """Send request via HTTP transport."""
        import aiohttp

        url = self.config.url
        if not url:
            return self._failed(strict, "no url configured")
        req_id = self._next_request_id()
        request = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": method,
            "params": params,
        }
        # The streamable-HTTP spec requires the client to accept both JSON and the
        # event-stream content type; without it some servers refuse or always stream.
        _headers = {
            "Accept": "application/json, text/event-stream",
            **(self.config.headers or {}),
        }
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    url,
                    json=request,
                    headers=_headers,
                ) as resp:
                    if resp.status == 200:
                        # Streamable-HTTP / SSE MCP servers answer a POST with a
                        # `text/event-stream` body (not plain JSON). `resp.json()` then
                        # fails and the tool list silently stayed empty. Parse the
                        # JSON-RPC response out of the event-stream `data:` lines.
                        ctype = (resp.headers.get("Content-Type") or "").lower()
                        if "text/event-stream" in ctype:
                            import json as _json

                            data = None
                            for line in (await resp.text()).splitlines():
                                line = line.strip()
                                if not line.startswith("data:"):
                                    continue
                                try:
                                    _msg = _json.loads(line[5:].strip())
                                except Exception:
                                    continue
                                if isinstance(_msg, dict) and (
                                    "result" in _msg or "error" in _msg
                                ):
                                    data = _msg
                                    break
                            if data is None:
                                logger.error(
                                    "MCP HTTP: no JSON-RPC response in event-stream reply"
                                )
                                return self._failed(
                                    strict,
                                    "no JSON-RPC response in the event-stream reply",
                                )
                        else:
                            data = await resp.json()
                        if "error" in data:
                            err = data["error"]
                            logger.error(
                                f"MCP HTTP error: {err.get('code')} {err.get('message')}"
                            )
                            return self._failed(
                                strict,
                                f"JSON-RPC error {err.get('code')}: {err.get('message')}",
                            )
                        return data.get("result")
        except MCPCallError:
            raise
        except Exception as e:
            logger.error(f"HTTP MCP request failed: {e}", exc_info=True)
            return self._failed(strict, f"HTTP request failed: {e}")
        return self._failed(strict, "no response")

    async def disconnect(self) -> None:
        if self._process:
            try:
                self._process.terminate()
                await self._process.wait()
            except Exception:
                logger.debug("MCP server process terminate failed", exc_info=True)
            self._process = None
        self._connected = False
        self.tools.clear()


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
            logger.error(f"Failed to parse MCP config from {path}: {e}", exc_info=True)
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
        for tool_name, conn in self._tool_index.items():
            tool = next((t for t in conn.tools if t.name == tool_name), None)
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
        for conn in self._servers.values():
            await conn.disconnect()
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
