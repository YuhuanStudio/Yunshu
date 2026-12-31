from __future__ import annotations

"""The MCP servers of the operator's own configuration (``YUNSHU_MCP_CONFIG`` / ``YUNSHU_MCP_SERVERS``).

``parse_servers`` reads both forms of the configuration. ``MCPServerConnection`` is one server: a process on this
machine (stdio) or an HTTP server (through ``mcp_connection``). ``MCPClientManager`` keeps them all: they connect side
by side without holding up the engine, a server that is not there is tried again, and each one says in the status what
state it is in. A request borrows a server by name through ``MCPServerHandle``, which applies the operator's limits.
"""

import asyncio
import contextlib
import json
import logging
import os
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from yunshu_common import process_group
from yunshu_common.background import FailedTicks

from . import settings
from .mcp_connection import (
    PROTOCOL_VERSION,
    SESSION_VERSIONS,
    STATELESS_VERSIONS,
    McpCallResult,
    McpError,
    McpTool,
    call_result,
    complete_result,
    stateless_meta,
)
from .mcp_oauth import AuthSettings, OAuthProvider, missing_scopes

logger = logging.getLogger(__name__)


_STDIO_LINE_LIMIT = (
    16 * 1024 * 1024
)  # asyncio's default 64 KiB breaks on one large tool result


_STOP_GRACE_S = 3.0  # after SIGTERM, before the server's process group is killed
_RETRY_S, _RETRY_MAX_S = (
    2.0,
    300.0,
)  # spacing of attempts to reach a server that is not there
_SIGN_IN_LOOK_S = (
    2.0  # how often a server that waits for a sign-in looks whether there was one
)
_LIST_FRESH_S = 300.0  # a stdio server's tool list is asked for again when it is older


@dataclass
class MCPTool:
    name: str
    description: str
    input_schema: dict = field(default_factory=dict)
    server_id: str = ""
    annotations: dict | None = None


class MCPCallError(McpError, RuntimeError):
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
    env: dict[str, str] = field(default_factory=dict)  # added to a stdio server's
    env_vars: list[str] = field(default_factory=list)  # passed on from the engine's
    auth: dict | None = None  # {"type": "oauth", ...}: how to sign in
    allowed_tools: list[str] | None = None  # None: all of them
    auto_approve: list[str] = field(default_factory=list)
    timeout: float | None = None  # seconds for one call; None: the general setting
    min_interval_s: dict[str, float] = field(default_factory=dict)  # tool: seconds
    max_concurrent_calls: int = 4  # shared across borrowers of this server
    max_result_chars: int = 16_000  # model context only; clients receive the original
    problem: str = ""  # why this entry cannot be used


_TRANSPORTS = {
    "stdio": "stdio",
    "sse": "sse",
    "http": "streamable_http",
    "streamable_http": "streamable_http",
    "streamable-http": "streamable_http",
    "streamableHttp": "streamable_http",
}


def _number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0


def _strings(v: Any) -> bool:
    return isinstance(v, list) and all(isinstance(x, str) for x in v)


def _string_map(v: Any) -> bool:
    return isinstance(v, dict) and all(isinstance(x, str) for x in v.values())


# field: (what it must be, the test for it)
_FIELDS: dict[str, tuple[str, Any]] = {
    "command": ("a string", lambda v: isinstance(v, str)),
    "args": ("a list of strings", _strings),
    "url": ("a string", lambda v: isinstance(v, str)),
    "headers": ("an object of strings", _string_map),
    "enabled": ("true or false", lambda v: isinstance(v, bool)),
    "env": ("an object of strings", _string_map),
    "env_vars": ("a list of strings", _strings),
    "auth": (
        'an object with "type": "oauth"',
        lambda v: isinstance(v, dict) and v.get("type", "oauth") == "oauth",
    ),
    "allowed_tools": ("a list of strings", _strings),
    "auto_approve": ("a list of strings", _strings),
    "timeout": ("a number of seconds above 0", lambda v: _number(v) and v > 0),
    "max_concurrent_calls": (
        "a positive integer",
        lambda v: isinstance(v, int) and not isinstance(v, bool) and v > 0,
    ),
    "max_result_chars": (
        "a positive integer",
        lambda v: isinstance(v, int) and not isinstance(v, bool) and v > 0,
    ),
    "min_interval_s": (
        "an object of seconds by tool name",
        lambda v: isinstance(v, dict) and all(_number(x) for x in v.values()),
    ),
}
# read above, or written by other programs into the same file and of no meaning here
_OTHER_KEYS = {"id", "name", "transport", "type", "description", "disabled"}


def parse_server(server_id: str, entry: Any) -> MCPServerConfig:
    """One entry of the configuration. A mistake in it makes this server unusable, with the reason in ``problem``, and
    leaves the others alone. Messages name keys, never values: a value may be a secret."""
    if not isinstance(entry, dict):
        return MCPServerConfig(server_id, problem="the entry is not an object")
    config = MCPServerConfig(server_id)
    wrong = []
    for key, (what, good) in _FIELDS.items():
        value = entry.get(key)
        if value is None:
            continue
        if good(value):
            setattr(config, key, value)
        else:
            wrong.append(f"{key} must be {what}")
    if entry.get("disabled") is True:
        config.enabled = False
    asked = entry.get("transport") or entry.get("type")
    if asked is None:
        asked = "streamable_http" if config.url and not config.command else "stdio"
    transport = _TRANSPORTS.get(asked) if isinstance(asked, str) else None
    if transport is None:
        wrong.append("transport must be stdio, sse or streamable_http")
    else:
        config.transport = transport
        needs = "command" if transport == "stdio" else "url"
        if not getattr(config, needs) and not any(w.startswith(needs) for w in wrong):
            wrong.append(f"a {transport} server needs {needs}")
    try:
        AuthSettings.read(config.auth)
    except ValueError as e:
        wrong.append(str(e))
    unknown = sorted(str(k) for k in entry.keys() - _FIELDS.keys() - _OTHER_KEYS)
    if unknown:
        logger.warning(
            "MCP server %s: unknown setting %s is ignored",
            server_id,
            ", ".join(unknown),
        )
    config.problem = "; ".join(wrong)
    return config


def parse_servers(servers: Any) -> list[MCPServerConfig]:
    """The servers of an object (``{"<id>": {...}}``) or an array (``[{"id": ...}]``)."""
    if isinstance(servers, dict):
        return [parse_server(str(sid), entry) for sid, entry in servers.items()]
    configs: list[MCPServerConfig] = []
    for i, entry in enumerate(servers if isinstance(servers, list) else []):
        name = entry.get("id") or entry.get("name") if isinstance(entry, dict) else None
        configs.append(parse_server(str(name or f"server-{i}"), entry))
    return configs


# what a stdio server inherits: enough to run programs, find its files and check certificates. The engine's own
# environment holds its token and the search keys; a server gets another variable only when its entry names it.
_INHERITED_ENV = (
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "TERM",
    "TMPDIR",
    "LANG",
    "LANGUAGE",
    "XDG_CACHE_HOME",
    "XDG_CONFIG_HOME",
    "XDG_DATA_HOME",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE",
    "NODE_EXTRA_CA_CERTS",
    "npm_config_cache",
    "NPM_CONFIG_CACHE",
)


def server_env(config: MCPServerConfig) -> dict[str, str]:
    """The environment of a stdio server's process."""
    names = (*_INHERITED_ENV, *config.env_vars)
    env = {k: os.environ[k] for k in names if k in os.environ}
    env.update((k, v) for k, v in os.environ.items() if k.startswith("LC_"))
    return {**env, **config.env}


class MCPServerConnection:
    """Represents a connection to a single MCP tool server.

    Manages tool discovery and execution for one server.
    """

    _next_id = 1  # Class-level monotonic ID counter for JSON-RPC requests

    def __init__(self, config: MCPServerConfig) -> None:
        self.config = config
        self.tools: list[MCPTool] = []
        self._connected = False
        self._retired = False
        self._process: asyncio.subprocess.Process | None = None
        self._http: Any = None  # the mcp_connection.McpConnection of an HTTP server
        # A single stdin/stdout pair is shared by every concurrent caller. Without
        # serialization, two coroutines interleave writes into stdin (corrupting the framed
        # JSON-RPC) and race readline() on stdout (one consumes the other's response → the
        # WRONG result returned to the wrong caller). Serialize each request/response round
        # trip; combined with id-matching this makes the transport concurrency-safe.
        self._stdio_lock = asyncio.Lock()
        self.call_slots = asyncio.Semaphore(config.max_concurrent_calls)
        # a stdio server that died (not one we disconnected): restarted by the next call, spaced apart
        self._down = False
        self._restart_lock = asyncio.Lock()
        self._retry_at = 0.0
        self._retry_s = _RETRY_S
        # connecting, connected, auth_required, failed, invalid, disabled
        self.state = "connecting"
        self.reason = ""
        self._connect_lock = asyncio.Lock()
        self._keeper: asyncio.Task | None = None
        self._wake = asyncio.Event()
        self._stateless: str | None = (
            None  # a stdio server of a version without a handshake
        )
        self._listed_at = 0.0
        self._tools_changed = False
        # a fixed Authorization header is the operator's choice; else a sign-in is used as soon as there is one
        fixed = any(k.lower() == "authorization" for k in config.headers)
        self._auth = (
            OAuthProvider(
                config.server_id,
                config.url,
                issuer=(config.auth or {}).get("issuer", ""),
            )
            if config.url and config.transport != "stdio" and not fixed
            else None
        )
        if config.problem:
            self._set("invalid", config.problem)
        elif not config.enabled:
            self._set("disabled")

    @property
    def is_connected(self) -> bool:
        process = self._process
        exited = process is not None and process.returncode is not None
        return (
            self._connected
            and not exited
            and (self._http is None or getattr(self._http, "connected", True))
        )

    def _set(self, state: str, reason: str = "") -> None:
        if self.config.url:  # it may carry a key
            reason = reason.replace(self.config.url, "the server")
        self.state, self.reason = state, reason

    def start(self) -> None:
        """Connect in the background and keep trying."""
        if self.state not in ("invalid", "disabled") and self._keeper is None:
            self._keeper = asyncio.create_task(self._keep())

    async def _keep(self) -> None:
        failed = FailedTicks(
            logger, f"reconnecting MCP server {self.config.server_id!r}"
        )
        delay = _RETRY_S
        while True:
            try:
                if await self._connect_once():
                    return
            except Exception:  # noqa: BLE001 - tried again after the delay
                failed()
            self._wake.clear()
            while self.state == "auth_required" and not self._wake.is_set():
                # only a sign-in helps; it may be done by the yunshu command, in another process
                if self._auth is not None and self._auth.changed():
                    self._wake.set()
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self._wake.wait(), _SIGN_IN_LOOK_S)
            if not self._wake.is_set():
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self._wake.wait(), delay)
            delay = min(delay * 2, _RETRY_MAX_S)

    async def _connect_once(self) -> bool:
        async with self._connect_lock:
            if self._retired or self.state in ("disabled", "invalid"):
                return False
            return self.is_connected or await self.connect()

    async def ensure(self) -> None:
        """Connected, or an ``MCPCallError`` that says why not. Somebody waits, so it is tried now."""
        if self._retired:
            raise MCPCallError("This MCP server configuration was removed or changed.")
        if self.config.transport == "stdio" and (self._connected or self._down):
            await self._restart_if_down()
        if self.is_connected:
            return
        if self.state in ("invalid", "disabled") or not await self._connect_once():
            raise MCPCallError(
                f"MCP server {self.config.server_id}: {self.reason or self.state}"
            )
        self._wake.set()

    async def connect(self) -> bool:
        """One attempt."""
        if self.config.transport == "stdio":
            ok = await self._connect_stdio()
        elif self.config.transport in ("sse", "streamable_http"):
            ok = await self._connect_http()
        else:
            return False
        if ok:
            self._set("connected")
        return ok

    async def fresh_tools(self) -> list[MCPTool]:
        """The tools, asked for again when the server said they changed or the list is old. A server that does not
        answer keeps the list it had."""
        await self.ensure()
        http = self._http
        changed = http.tools_changed if http is not None else self._tools_changed
        fresh_s = http.tools_fresh_s if http is not None else _LIST_FRESH_S
        if changed or asyncio.get_running_loop().time() - self._listed_at > fresh_s:
            try:
                await (
                    self._list_http()
                ) if http is not None else await self._discover_tools()
            except McpError as e:
                logger.warning(
                    "MCP server %s: the tool list was not renewed: %s",
                    self.config.server_id,
                    e.message,
                )
        return self.tools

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
                env=server_env(self.config),
                start_new_session=True,  # so the whole tree can be ended
            )
            self._group_watch = process_group.watch(self._process)
            self._connected = True
            await self._initialize()
            await self._discover_tools()
            return True
        except Exception as e:
            self._note_failure(f"{type(e).__name__}: {e}", exc_info=True)
            await self.disconnect()  # the child must not outlive a failed connect
            return False

    async def _connect_http(self) -> bool:
        """Connect to an HTTP MCP server through the one protocol implementation (``mcp_connection``: streamable HTTP
        with the legacy SSE fallback, session id, size and time limits). Servers named in the operator's own
        configuration may be on this machine or the LAN, so private addresses are allowed."""
        from .mcp_connection import McpConnection

        if not self.config.url:
            return False
        options: dict[str, Any] = {}
        if self.config.timeout:
            options["timeout"] = self.config.timeout
        old, self._http = self._http, None
        if old is not None:
            await old.close()
        conn = McpConnection(
            self.config.url,
            headers=dict(self.config.headers or {}),
            allow_private=True,
            auth=self._auth,
            **options,
        )
        try:
            await conn.connect()
            self._http = conn
            self._connected = True
            await self._list_http()
        except (McpError, OSError) as e:
            if not (isinstance(e, McpError) and self._refused(e)):
                self._note_failure(
                    f"the server could not be connected (HTTP {e.status})"
                    if isinstance(e, McpError) and e.status
                    else "the server could not be connected"
                )
            await self.disconnect()
            return False
        logger.info(
            "Discovered %d tools from %s", len(self.tools), self.config.server_id
        )
        return True

    def _refused(self, e: McpError) -> bool:
        """Whether the server wants a sign-in, or one with more rights; then the state says so."""
        name = self.config.server_id
        if e.status == 401 and self._auth is not None:
            why = f"the server wants a sign-in: yunshu mcp login {name}"
        elif self._auth is not None and (
            scopes := missing_scopes(e, self._auth.store, name, self.config.url)
        ):
            why = f"the sign-in lacks a right: yunshu mcp login {shlex.quote(name)} --scopes {shlex.quote(' '.join(scopes))}"
        elif e.status == 401:
            why = "the server refuses the configured Authorization header"
        else:
            return False
        self._note_failure(why, state="auth_required")
        return True

    def _note_failure(
        self, reason: str, *, state: str = "failed", exc_info: bool = False
    ) -> None:
        again = (state, reason) == (self.state, self.reason)
        self._set(state, reason)
        # the same failure of a later attempt is not news
        logger.log(
            logging.DEBUG if again else logging.ERROR,
            "Failed to connect to MCP server %s: %s",
            self.config.server_id,
            self.reason,
            exc_info=exc_info and not again,
        )

    async def _list_http(self) -> None:
        self._take(await self._http.list_tools())

    def _take(self, tools: list[McpTool]) -> None:
        self.tools[:] = [
            MCPTool(
                name=t.name,
                description=t.description,
                input_schema=t.input_schema,
                server_id=self.config.server_id,
                annotations=t.annotations,
            )
            for t in tools
        ]
        self._listed_at = asyncio.get_running_loop().time()
        self._tools_changed = False

    async def _initialize(self) -> None:
        """MCP spec: a client MUST send ``initialize`` (then the ``notifications/initialized``
        notification) before any other request. Previously we jumped straight to ``tools/list``,
        so a spec-conformant server rejected/ignored it → ``self.tools`` stayed empty → the tool
        never registered → every later ``call_tool`` raised KeyError and was silently treated as
        "not an MCP tool". Best-effort: a lenient server that didn't need it is unaffected."""
        self._stateless = None
        try:
            res = await self._send_request(
                "initialize",
                {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "yunshu", "version": "1.0"},
                },
                strict=True,
            )
        except MCPCallError:
            logger.debug("MCP initialize handshake failed (continuing)", exc_info=True)
            if self._down:
                raise
            await self._discover_stateless()
            return
        version = (res or {}).get("protocolVersion") or PROTOCOL_VERSION
        if version not in SESSION_VERSIONS:
            raise MCPCallError(
                f"the server speaks protocol version {str(version)[:40]}, which Yunshu does not"
            )
        await self._send_notification("notifications/initialized", {})

    async def _discover_stateless(self) -> None:
        """A server of a version without a handshake answers ``server/discover`` instead."""
        self._stateless = STATELESS_VERSIONS[0]
        found = await self._send_request("server/discover", {}) or {}
        offered = found.get("supportedVersions")
        self._stateless = next(
            (v for v in STATELESS_VERSIONS if v in (offered or [])), None
        )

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
        found: list[McpTool] = []
        cursor = None
        for _ in range(20):
            result = await self._send_request(
                "tools/list", {"cursor": cursor} if cursor else {}
            )
            if not result or "tools" not in result:
                if not found:
                    return
                break
            found += [
                McpTool(
                    t.get("name", ""),
                    t.get("description", ""),
                    t.get("inputSchema", {}),
                    t.get("annotations"),
                )
                for t in result["tools"]
            ]
            cursor = result.get("nextCursor")
            if not cursor:
                break
        self._take(found)
        logger.info("Discovered %d tools from %s", len(found), self.config.server_id)

    async def call_tool(self, tool_name: str, arguments: dict) -> Any:
        """Execute a tool call on this server; the JSON-RPC ``result``. A failure is an ``MCPCallError``."""
        if self.config.transport == "stdio":
            await self._restart_if_down()
        if self.config.transport != "stdio":
            await self.ensure()
        if self._http is not None:
            try:
                return (await self._http.call_tool(tool_name, arguments)).raw
            except McpError as e:
                if not getattr(self._http, "connected", True):
                    self._connected = False
                    self._set("failed", "the HTTP connection was lost")
                reason = self.reason if self._refused(e) else e.message
                raise MCPCallError(
                    f"MCP server {self.config.server_id}: {reason}",
                    e.code,
                    status=e.status,
                    www_authenticate=e.www_authenticate,
                    uncertain=e.uncertain,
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
                self._set("connected")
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
        self._set("failed", "the server stopped")

    def _failed(self, strict: bool, reason: str, uncertain: bool = False) -> None:
        """A request that got no answer: ``None`` for the best-effort calls (initialize, tools/list), an error for a
        tool call, whose failure must not look like an empty result."""
        if strict:
            raise MCPCallError(
                f"MCP server {self.config.server_id}: {reason}", uncertain=uncertain
            )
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
        if self._stateless:
            params = {**params, "_meta": stateless_meta(self._stateless)}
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
            except asyncio.CancelledError:
                await self._cancel_stdio(req_id, method)
                raise

            try:
                if self._process.stdout:
                    # Read lines until we get the response whose id MATCHES our request
                    # (skip notifications, and skip a stray response for a different id).
                    deadline = asyncio.get_event_loop().time() + (
                        self.config.timeout or 30.0
                    )
                    while True:
                        remaining = deadline - asyncio.get_event_loop().time()
                        if remaining <= 0:
                            logger.warning(
                                f"MCP stdio timeout waiting for response to {method}"
                            )
                            raise TimeoutError
                        try:
                            response_line = await asyncio.wait_for(
                                self._process.stdout.readline(), timeout=remaining
                            )
                        except (ValueError, asyncio.LimitOverrunError):
                            # A line past the stream limit leaves the buffer undefined: the server is unusable.
                            logger.error(
                                "MCP stdio: response line over %d bytes",
                                _STDIO_LINE_LIMIT,
                            )
                            await self._lost()
                            return self._failed(
                                strict, "response line over the size limit", True
                            )
                        if not response_line:
                            await self._lost()
                            return self._failed(
                                strict, "the server closed the connection", True
                            )
                        try:
                            response = json.loads(response_line.decode())
                        except json.JSONDecodeError:
                            logger.debug("MCP stdio: skipping non-JSON line")
                            continue
                        if isinstance(response, dict) and "method" in response:
                            # the server's own message; its request ids are not ours
                            await self._side_message(response)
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
                        return complete_result(response.get("result"))
            except (TimeoutError, asyncio.CancelledError) as exc:
                await self._cancel_stdio(req_id, method)
                if isinstance(exc, asyncio.CancelledError):
                    raise
                return self._failed(strict, "timed out waiting for the response", True)
        return self._failed(strict, "no response")

    async def _cancel_stdio(self, req_id: int, method: str) -> None:
        """The caller holds the pipe lock, including while a cancelled write is being drained."""
        if method == "initialize" or not (self._process and self._process.stdin):
            return
        payload = {
            "jsonrpc": "2.0",
            "method": "notifications/cancelled",
            "params": {
                "requestId": req_id,
                "reason": "The caller cancelled or timed out",
            },
        }
        with contextlib.suppress(OSError, RuntimeError, TimeoutError):
            async with asyncio.timeout(1.0):
                self._process.stdin.write((json.dumps(payload) + "\n").encode())
                await self._process.stdin.drain()

    async def _side_message(self, msg: dict) -> None:
        """A changed tool list, or a request of the server: only ``ping`` was ever offered a result. The caller holds
        the pipe."""
        if msg["method"] == "notifications/tools/list_changed":
            self._tools_changed = True
        if msg.get("id") is None or not (self._process and self._process.stdin):
            return
        answer: dict[str, Any] = {"jsonrpc": "2.0", "id": msg["id"]}
        if msg["method"] == "ping":
            answer["result"] = {}
        else:
            answer["error"] = {"code": -32601, "message": "Method not found"}
        with contextlib.suppress(OSError, RuntimeError):
            self._process.stdin.write((json.dumps(answer) + "\n").encode())
            await self._process.stdin.drain()

    async def close(self) -> None:
        """Disconnect and stop trying."""
        self._retired = True
        self._set("disabled")
        keeper, self._keeper = self._keeper, None
        if keeper is not None:
            keeper.cancel()
            await asyncio.gather(keeper, return_exceptions=True)
        await self.disconnect()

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
            await process_group.stop(process, _STOP_GRACE_S, _STOP_GRACE_S)
        except Exception:
            logger.warning("MCP server process did not end", exc_info=True)


def default_config_path() -> Path:
    """Where the servers are written when ``YUNSHU_MCP_CONFIG`` names no other file."""
    return settings.state_dir() / "mcp.json"


def configured_servers(config_path: str | None = None) -> list[MCPServerConfig]:
    """The servers of the configuration, without connecting to them."""
    return MCPClientManager()._configs(config_path or settings.get("YUNSHU_MCP_CONFIG"))


class MCPServerHandle:
    """A configured server as one request uses it: the shared connection under the operator's limits. Closing it is not
    the borrower's business, so it has no ``close``."""

    def __init__(self, conn: MCPServerConnection) -> None:
        self._conn = conn
        self.config = conn.config

    def _allowed(self, name: str) -> bool:
        return self.config.allowed_tools is None or name in self.config.allowed_tools

    async def list_tools(self) -> list[McpTool]:
        return [
            McpTool(
                t.name,
                t.description or "",
                t.input_schema or {"type": "object", "properties": {}},
                t.annotations,
            )
            for t in await self._conn.fresh_tools()
            if self._allowed(t.name)
        ]

    async def call_tool(self, name: str, arguments: dict) -> McpCallResult:
        if not self._allowed(name):
            raise MCPCallError(
                f"MCP server {self.config.server_id}: the operator does not allow the tool {name}"
            )
        async with self._conn.call_slots:
            await self._conn.ensure()
            # A configuration reload retires the old connection, so a queued borrower must pass ensure again.
            return call_result(await self._conn.call_tool(name, arguments) or {})


class MCPClientManager:
    """All configured servers, by name."""

    def __init__(self) -> None:
        self._servers: dict[str, MCPServerConnection] = {}
        self._config_path: str | None = None
        self._watcher: asyncio.Task | None = None
        self._stop_watching = asyncio.Event()
        self._reload_lock = asyncio.Lock()
        self._signature: tuple = ()

    def _configs(
        self, config_path: str | None, *, strict: bool = False
    ) -> list[MCPServerConfig]:
        from .mcp_config import ConfigError, read_servers
        from .mcp_config import config_path as choose_path

        path = choose_path(config_path)
        try:
            if path.exists():
                # An empty file configuration is authoritative too; removing the last entry must not revive env servers.
                return read_servers(path)
            return parse_servers(settings.get("YUNSHU_MCP_SERVERS") or [])
        except (ConfigError, settings.SettingError):
            if strict:
                raise
            logger.error(
                "Failed to parse MCP config (the file must be JSON; YAML is not supported)"
            )
            return []

    def _add(self, configs: list[MCPServerConfig]) -> list[MCPServerConnection]:
        for config in configs:
            if config.problem:
                logger.error(
                    "MCP server %s is not used: %s", config.server_id, config.problem
                )
            self._servers[config.server_id] = MCPServerConnection(config)
        return [
            c for c in self._servers.values() if c.state not in ("invalid", "disabled")
        ]

    def start(self, config_path: str | None = None) -> int:
        """Read the configuration and connect in the background; the number of servers in it."""
        for conn in self._add(self._configs(config_path)):
            conn.start()
        self._watch(config_path)
        return len(self._servers)

    async def load_config(self, config_path: str | None = None) -> int:
        """Read the configuration and try every server once, side by side; the number that connected."""
        conns = self._add(self._configs(config_path))
        self._watch(config_path)
        return sum(await asyncio.gather(*(c._connect_once() for c in conns)))

    def _parse_config_file(self, path: Path) -> list[MCPServerConfig]:
        from .mcp_config import ConfigError, read_servers

        try:
            return read_servers(path)
        except ConfigError:
            logger.error(
                "Failed to parse MCP config (the file must be JSON; YAML is not supported)"
            )
            return []

    def _watch(self, config_path: str | None) -> None:
        self._config_path = config_path or settings.get("YUNSHU_MCP_CONFIG")
        self._signature = self._file_signature()
        if self._watcher is None:
            self._watcher = asyncio.create_task(self._watch_file())

    def _file_signature(self) -> tuple:
        from .mcp_config import config_path

        path = config_path(self._config_path)
        try:
            stat = path.stat()
            return (str(path), stat.st_ino, stat.st_mtime_ns, stat.st_size)
        except OSError:
            return (str(path),)

    async def _watch_file(self) -> None:
        failed = FailedTicks(logger, "watching the MCP configuration")
        while not self._stop_watching.is_set():
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._stop_watching.wait(), _SIGN_IN_LOOK_S)
            if self._stop_watching.is_set():
                break
            try:
                signature = self._file_signature()
                if signature != self._signature:
                    try:
                        await self.reload()
                    except (OSError, ValueError):
                        self._signature = signature
                        logger.warning(
                            "The changed MCP configuration is not readable JSON; keeping the last valid servers"
                        )
            except Exception:  # noqa: BLE001 - later changes are still picked up
                failed()

    async def reload(self) -> None:
        """Re-read the file, retaining unchanged connections and retiring changed/removed handles."""
        async with self._reload_lock:
            signature = self._file_signature()
            configs = {
                c.server_id: c for c in self._configs(self._config_path, strict=True)
            }
            retired = [
                c for sid, c in self._servers.items() if configs.get(sid) != c.config
            ]
            # Retired handles fail before any await; they cannot reconnect with old permissions.
            for conn in retired:
                conn._retired = True
            await asyncio.gather(*(c.close() for c in retired))
            self._servers = {
                sid: self._servers[sid]
                if sid in self._servers and self._servers[sid].config == config
                else MCPServerConnection(config)
                for sid, config in configs.items()
            }
            for conn in self._servers.values():
                conn.start()
            self._signature = signature

    async def reconnect(self, name: str) -> None:
        """Try a server again now, dropping its old session without replaying a tool call."""
        await self.reload()
        async with self._reload_lock:
            old = self._servers.get(name)
            if old is None:
                raise KeyError(name)
            await old.close()
            conn = self._servers[name] = MCPServerConnection(old.config)
            await conn._connect_once()
            conn.start()

    def tool_names(self, name: str) -> list[dict]:
        """Every tool a connected server has (the operator's lists not applied): its name, and whether the
        server says it only reads."""
        conn = self._servers.get(name)
        return [
            {
                "name": t.name,
                "read_only": bool((t.annotations or {}).get("readOnlyHint")),
            }
            for t in (conn.tools if conn is not None else [])
        ]

    def server(self, name: str) -> MCPServerHandle | None:
        """The configured server of this name, to list and call its tools."""
        conn = self._servers.get(name)
        return MCPServerHandle(conn) if conn is not None else None

    async def call_tool(
        self, tool_name: str, arguments: dict, server_id: str | None = None
    ) -> Any:
        """The JSON-RPC result of a tool. ``server_id`` is needed when two servers have a tool of this name."""
        at = [
            c
            for sid, c in self._servers.items()
            if server_id in (None, sid) and any(t.name == tool_name for t in c.tools)
        ]
        if not at:
            raise KeyError(f"Tool '{tool_name}' not found in any connected MCP server")
        if len(at) > 1:
            names = ", ".join(c.config.server_id for c in at)
            raise KeyError(
                f"Tool '{tool_name}' exists on several MCP servers ({names})"
            )
        return await at[0].call_tool(tool_name, arguments)

    def get_tools_as_openai(self) -> list[dict]:
        """Get all tools in OpenAI function format; a name two servers use gets its server's name in front."""
        tools = [
            (sid, t.name, t) for sid, conn in self._servers.items() for t in conn.tools
        ]
        times: dict[str, int] = {}
        for _, name, _ in tools:
            times[name] = times.get(name, 0) + 1
        return [
            {
                "type": "function",
                "function": {
                    "name": name if times[name] == 1 else f"{sid}__{name}",
                    "description": tool.description,
                    "parameters": tool.input_schema,
                },
            }
            for sid, name, tool in tools
        ]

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
            "connected_servers": sum(c.is_connected for c in self._servers.values()),
            "total_tools": sum(len(c.tools) for c in self._servers.values()),
            "servers": {
                sid: {
                    "connected": conn.is_connected,
                    "state": conn.state,
                    "transport": conn.config.transport,
                    "tools": len(conn.tools),
                    **({"reason": conn.reason} if conn.reason else {}),
                }
                for sid, conn in self._servers.items()
            },
        }

    async def disconnect_all(self) -> None:
        self._stop_watching.set()
        if self._watcher is not None:
            await self._watcher
            self._watcher = None
        await asyncio.gather(
            *(conn.close() for conn in self._servers.values()),
            return_exceptions=True,
        )
        self._servers.clear()


# Singleton
_instance: MCPClientManager | None = None


def get_mcp_client_manager() -> MCPClientManager | None:
    return _instance


async def init_mcp_client(config_path: str | None = None) -> MCPClientManager:
    """The configured servers, connecting. Returns at once: the engine does not wait for them."""
    global _instance
    _instance = MCPClientManager()
    _instance.start(config_path)
    return _instance
