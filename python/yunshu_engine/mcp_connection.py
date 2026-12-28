"""Server-side MCP client for the connector features (Anthropic ``mcp_servers``, OpenAI Responses
``{"type": "mcp"}`` tools) and for the servers of the operator's own configuration.

A :class:`McpConnection` speaks MCP over HTTP in every published form:

- the session versions (``2024-11-05`` to ``2025-11-25``): ``initialize``, then a POST per JSON-RPC message; the reply
  is JSON or an SSE stream (resumed by ``Last-Event-ID`` when the server ends it early), the session id is echoed, and
  a session the server has forgotten (404) is opened again;
- ``2026-07-28``: no handshake and no session, every request names its version and capabilities itself. It is used when
  a server refuses ``initialize``; a server that speaks both is talked to in a session, which every such server offers;
- the older HTTP+SSE transport (GET the stream, read the ``endpoint`` event, POST there).

Connections named by a request live as long as the request; configured ones live for days, so nothing here is fixed at
connect time: headers are asked from the ``auth`` provider for every request, and an address that stops answering is
resolved again. A request is only ever sent twice when the server certainly did not take the first one.

``yunshu_engine.mcp_client`` (the startup-configured pool of stdio / HTTP servers for the engine's own tool
use) speaks HTTP through this same class; only its stdio transport lives there. Connector servers are named by
the API request itself, so they are SSRF-pinned by default; configured servers set ``allow_private``.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Protocol

import httpx

from yunshu_engine import settings
from yunshu_engine.netguard import (
    Target,
    UrlNotAllowedError,
    join_url,
    origin_of,
    pin_request,
    resolve_target,
    same_origin,
)
from yunshu_engine.private_http import private_stream
from yunshu_engine.sse_frames import SSEFramer

logger = logging.getLogger(__name__)

# newest first; the first one is asked for, any of them is accepted
SESSION_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
PROTOCOL_VERSION = SESSION_VERSIONS[0]
# versions without a handshake: each request carries its version and capabilities
STATELESS_VERSIONS = ("2026-07-28",)
# the MCP-Protocol-Version header came with this one
_VERSION_HEADER_SINCE = "2025-06-18"

_UNSUPPORTED_VERSION, _HEADER_MISMATCH = -32022, -32020
_META = "io.modelcontextprotocol/"
_CLIENT_INFO = {"name": "yunshu", "version": "1"}
# failures before the request left this machine
_NOT_SENT = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)
_SIDE_MESSAGES = 32  # requests of the server answered per stream
_LIST_FRESH_S = 300.0  # a tool list older than this is asked for again before use


class McpError(Exception):
    """``status`` and ``www_authenticate`` are the HTTP answer's, ``data`` the JSON-RPC error's. ``uncertain``: the
    server may have carried the request out although no answer arrived."""

    def __init__(
        self,
        message: str,
        code: int | None = None,
        *,
        status: int | None = None,
        www_authenticate: str | None = None,
        data: Any = None,
        uncertain: bool = False,
    ):
        super().__init__(message)
        self.message = message
        self.code = code
        self.status = status
        self.www_authenticate = www_authenticate
        self.data = data
        self.uncertain = uncertain


class McpAuth(Protocol):
    """Where a connection gets its credentials. Asked for every request, so a renewed token is used at once."""

    async def headers(self) -> dict[str, str]: ...

    async def refused(self, error: McpError) -> bool:
        """The server answered 401. True when new credentials are there and the request may be sent once more."""
        ...


@dataclass
class McpTool:
    name: str
    description: str = ""
    input_schema: dict = field(
        default_factory=lambda: {"type": "object", "properties": {}}
    )
    annotations: dict | None = None


@dataclass
class McpCallResult:
    text: str
    content: list[dict]
    is_error: bool
    raw: dict


def call_result(res: dict) -> McpCallResult:
    """A ``tools/call`` result with its content as text beside the original."""
    content = res.get("content") or []
    parts = []
    for c in content:
        if not isinstance(c, dict):
            parts.append(json.dumps(c, default=str))
        elif c.get("type") == "text":
            parts.append(c.get("text", ""))
        elif c.get("type") in ("image", "audio"):
            parts.append(f"[{c['type']}: {c.get('mimeType', '')}]")
        elif c.get("type") == "resource":
            r = c.get("resource") or {}
            parts.append(r.get("text") or f"[resource {r.get('uri', '')}]")
        else:
            parts.append(json.dumps(c))
    if not parts and res.get("structuredContent") is not None:
        parts.append(json.dumps(res["structuredContent"]))
    return McpCallResult("\n".join(parts), content, bool(res.get("isError")), res)


def stateless_meta(version: str) -> dict:
    """The ``_meta`` every request of a version without a handshake carries."""
    return {
        f"{_META}protocolVersion": version,
        f"{_META}clientInfo": _CLIENT_INFO,
        f"{_META}clientCapabilities": {},
    }


def complete_result(res: Any) -> Any:
    """The result, unless it is a request for more input (``input_required``), which this client never offered."""
    if isinstance(res, dict) and res.get("resultType", "complete") != "complete":
        raise McpError(
            "the server asks for further input (sampling, elicitation or roots), which Yunshu does not offer"
        )
    return res


def _frame_messages(frame) -> Iterator[Any]:
    """The JSON-RPC messages of one SSE frame (none for a comment, a non-JSON ``data:`` or an empty frame)."""
    if frame.data:
        with contextlib.suppress(ValueError):
            msg = json.loads(frame.data)
            yield from msg if isinstance(msg, list) else [msg]


def _frame_field(frame, name: bytes) -> str | None:
    """The last ``id:`` or ``retry:`` line of a frame."""
    value = None
    for line in frame.raw.split(b"\n"):
        if line.startswith(name + b":"):
            value = line[len(name) + 1 :].strip().decode("utf-8", "replace")
    return value


def header_value(value: Any) -> str:
    """A parameter or name as a header value: plain ASCII as it is, everything else in the base64 form of the
    2026-07-28 transport."""
    text = str(value).lower() if isinstance(value, bool) else str(value)
    plain = (
        text == text.strip(" \t")
        and all(c == "\t" or " " <= c <= "~" for c in text)
        and not (text.startswith("=?base64?") and text.endswith("?="))
    )
    if plain:
        return text
    return f"=?base64?{base64.b64encode(text.encode()).decode()}?="


_TOKEN = re.compile(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+")


def mirrored_params(schema: Any) -> dict[tuple[str, ...], str]:
    """``{property path: header name}`` of the ``x-mcp-header`` marks in a tool's input schema. ``ValueError`` for a
    mark the 2026-07-28 transport does not allow; such a tool must not be offered."""
    found: dict[tuple[str, ...], str] = {}
    marks = 0

    def count(node: Any) -> int:
        if isinstance(node, dict):
            # a property that happens to be called x-mcp-header holds a schema, a mark holds a string
            own = isinstance(node.get("x-mcp-header"), str)
            return own + sum(count(v) for v in node.values())
        return sum(count(v) for v in node) if isinstance(node, list) else 0

    def walk(node: Any, path: tuple[str, ...]) -> None:
        nonlocal marks
        props = node.get("properties") if isinstance(node, dict) else None
        for name, sub in props.items() if isinstance(props, dict) else ():
            if not isinstance(sub, dict):
                continue
            here = (*path, name)
            mark = sub.get("x-mcp-header")
            if isinstance(mark, str):
                marks += 1
                if not _TOKEN.fullmatch(mark):
                    raise ValueError(
                        f"x-mcp-header of {'.'.join(here)} is not a header name"
                    )
                if sub.get("type") not in ("string", "integer", "boolean"):
                    raise ValueError(
                        f"x-mcp-header on {'.'.join(here)}, which is not a string, integer or boolean"
                    )
                if mark.lower() in {v.lower() for v in found.values()}:
                    raise ValueError(f"x-mcp-header {mark} is used twice")
                found[here] = mark
            walk(sub, here)

    walk(schema, ())
    if count(schema) != marks:
        raise ValueError(
            "x-mcp-header on a property that is not reachable by properties alone"
        )
    return found


def _reply_for(msg, rid: int) -> dict | None:
    """Classify one JSON-RPC message against the request id ``rid``.

    ``None``: not the reply (a server notification, a server-to-client request, another id).
    Raises :class:`McpError` for a message that claims to be the reply but is malformed.
    """
    if not isinstance(msg, dict):
        raise McpError("MCP server sent a JSON-RPC message that is not an object")
    if "method" in msg or "id" not in msg:
        return None
    if type(msg["id"]) is not int or msg["id"] != rid:
        return None
    if msg.get("jsonrpc") != "2.0":
        raise McpError("MCP reply is not JSON-RPC 2.0")
    has_result, has_error = "result" in msg, "error" in msg
    if has_result == has_error:
        raise McpError("MCP reply must carry exactly one of result and error")
    if has_error:
        if not isinstance(msg["error"], dict):
            raise McpError("MCP reply error is not an object")
    elif not isinstance(msg["result"], dict):
        raise McpError("MCP reply result is not an object")
    return msg


def _unwrap(msg: dict):
    if "error" in msg:
        e = msg["error"]
        code = e.get("code")
        raise McpError(
            str(e.get("message", "MCP error")),
            code if isinstance(code, int) else None,
            data=e.get("data"),
        )
    return msg["result"]


class McpConnection:
    def __init__(
        self,
        url: str,
        *,
        headers: dict | None = None,
        authorization: str | None = None,
        timeout: float | None = None,
        allow_private: bool | None = None,
        max_bytes: int | None = None,
        client: httpx.AsyncClient | None = None,
        auth: McpAuth | None = None,
    ):
        self.url = url
        self.auth = auth
        self.headers = {
            "Accept": "application/json, text/event-stream",
            **(headers or {}),
        }
        if authorization:
            self.headers["Authorization"] = (
                authorization if " " in authorization else f"Bearer {authorization}"
            )
        self.timeout = timeout or float(settings.get("YUNSHU_MCP_CONNECTOR_TIMEOUT"))
        self.max_bytes = max_bytes or int(
            settings.get("YUNSHU_MCP_CONNECTOR_MAX_BYTES")
        )
        self.allow_private = (
            bool(settings.get("YUNSHU_MCP_CONNECTOR_ALLOW_PRIVATE"))
            if allow_private is None
            else allow_private
        )
        self._client = client
        self._own = client is None
        self._sid: str | None = None
        self._id = 0
        self.connected = False
        self._legacy_post: str | None = None
        self._legacy_task: asyncio.Task | None = None
        self._legacy_waiters: dict[int, asyncio.Future] = {}
        self._targets: dict[tuple, Target] = {}
        self._session_lock = asyncio.Lock()
        self._mirrored: dict[str, dict[tuple[str, ...], str]] = {}
        self.server_info: dict = {}
        self.version: str | None = None  # what this server and this client agreed on
        self.tools_changed = False  # the server said so since the last list_tools()
        self.tools_fresh_s = _LIST_FRESH_S

    @property
    def stateless(self) -> bool:
        return self.version in STATELESS_VERSIONS

    # ── lifecycle ────────────────────────────────────────────────────────────
    async def __aenter__(self):
        await self.connect()
        return self

    async def __aexit__(self, *exc):
        await self.close()

    async def connect(self):
        """Open the connection. On any failure (or cancellation) everything this connection owns
        is closed before the exception propagates."""
        try:
            await self._connect()
            self.connected = True
        except BaseException:
            await self.close()
            raise

    async def _connect(self):
        try:
            async with asyncio.timeout(self.timeout):
                await self._target(self.url)
        except TimeoutError as e:
            raise McpError(f"MCP connect timed out after {self.timeout:g}s") from e
        if self._client is None:
            # trust_env off: a proxy from the environment would bypass the pinned address
            self._client = httpx.AsyncClient(
                timeout=self.timeout, follow_redirects=False, trust_env=False
            )
        try:
            await self._open_session()
        except _NeedsLegacyError as e:
            if e.answered and await self._open_stateless():
                return
            await self._open_legacy()
            await self._open_session()
        except McpError as e:
            # A server of the newest version has no initialize and says so in a JSON-RPC error. Asking for a session
            # first costs the many servers that have one nothing; asking them the new way first makes some hang.
            if e.code is None or e.status in (401, 403) or self._legacy_post:
                raise
            if not await self._open_stateless():
                raise

    async def _open_session(self):
        self._sid, self.version = None, None
        res = (
            await self._request(
                "initialize",
                {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": _CLIENT_INFO,
                },
            )
            or {}
        )
        # a server that names none is taken at the version that was asked for
        version = res.get("protocolVersion") or PROTOCOL_VERSION
        if version not in SESSION_VERSIONS:
            raise McpError(
                f"MCP server speaks protocol version {str(version)[:40]}, which Yunshu does not "
                f"(it speaks {', '.join((*STATELESS_VERSIONS, *SESSION_VERSIONS))})"
            )
        self.version = version
        self.server_info = res.get("serverInfo") or {}
        await self._notify("notifications/initialized", {})

    async def _open_stateless(self) -> bool:
        """Whether the server speaks a version without a handshake."""
        self._sid, self.version = None, STATELESS_VERSIONS[0]
        try:
            res = await self._request("server/discover", {}) or {}
            offered = res.get("supportedVersions")
        except McpError as e:
            if e.status in (401, 403):
                raise
            if e.code != _UNSUPPORTED_VERSION:
                self.version = None
                return False
            res, offered = {}, (e.data or {}).get("supported")
        offered = offered if isinstance(offered, list) else []
        version = next((v for v in STATELESS_VERSIONS if v in offered), None)
        if version is None:
            self.version = None
            if not offered:
                return False
            raise McpError(
                f"MCP server speaks only protocol versions {', '.join(map(str, offered))[:120]}, which Yunshu does not"
            )
        self.version = version
        meta = res.get("_meta")
        self.server_info = (
            meta.get(f"{_META}serverInfo") if isinstance(meta, dict) else None
        ) or {}
        return True

    async def close(self):
        self.connected = False
        if self._legacy_task:
            self._legacy_task.cancel()
            with contextlib.suppress(BaseException):
                await self._legacy_task
            self._legacy_task = None
        for fut in self._legacy_waiters.values():
            if not fut.done():
                fut.cancel()
        self._legacy_waiters.clear()
        if self._sid and self._client and not self._legacy_post:
            with contextlib.suppress(Exception):
                await self._call(
                    "DELETE", self.url, headers=await self._hdr(), timeout=3
                )
        if self._own and self._client:
            await self._client.aclose()
        self._client = None

    # ── public calls ─────────────────────────────────────────────────────────
    async def list_tools(self) -> list[McpTool]:
        tools: list[McpTool] = []
        mirrored: dict[str, dict[tuple[str, ...], str]] = {}
        self.tools_changed = False
        cursor = None
        for _ in range(20):
            res = await self._request(
                "tools/list", {"cursor": cursor} if cursor else {}
            )
            listed = (res or {}).get("tools", [])
            if not isinstance(listed, list):
                raise McpError("MCP tools/list did not return a list of tools")
            for t in listed:
                if not isinstance(t, dict) or not isinstance(t.get("name"), str):
                    raise McpError("MCP tools/list returned a malformed tool entry")
                if self.stateless:
                    try:
                        mirrored[t["name"]] = mirrored_params(t.get("inputSchema"))
                    except ValueError as e:
                        logger.warning(
                            "MCP tool %r is not offered: %s", t["name"][:80], e
                        )
                        continue
                tools.append(
                    McpTool(
                        t.get("name", ""),
                        t.get("description", "") or "",
                        t.get("inputSchema") or {"type": "object", "properties": {}},
                        t.get("annotations"),
                    )
                )
            ttl = (res or {}).get("ttlMs")
            if isinstance(ttl, (int, float)) and not isinstance(ttl, bool):
                self.tools_fresh_s = min(max(ttl / 1000, 0.0), 86400.0)
            cursor = (res or {}).get("nextCursor")
            if not cursor:
                break
        self._mirrored = mirrored
        return tools

    async def call_tool(self, name: str, arguments: dict) -> McpCallResult:
        params = {"name": name, "arguments": arguments or {}}
        try:
            try:
                res = await self._request("tools/call", params)
            except McpError as e:
                if e.code != _HEADER_MISMATCH or not self.stateless:
                    raise
                await self.list_tools()  # the tool's marked parameters changed; the call itself was refused unread
                res = await self._request("tools/call", params)
        except McpError as e:
            if e.uncertain:
                e.message += (
                    "; whether the tool ran is not known, so it was not called again"
                )
                e.args = (e.message,)
            raise
        return call_result(res or {})

    # ── transport ────────────────────────────────────────────────────────────
    async def _hdr(self, body: dict | None = None) -> dict:
        h = {**self.headers, **(await self.auth.headers() if self.auth else {})}
        if self._sid:
            h["Mcp-Session-Id"] = self._sid
        if self.version and self.version >= _VERSION_HEADER_SINCE:
            h["MCP-Protocol-Version"] = self.version
        if self.stateless and body:
            params = body["params"]
            h["Mcp-Method"] = body["method"]
            if body["method"] == "tools/call":
                h["Mcp-Name"] = header_value(params["name"])
                for path, mark in self._mirrored.get(params["name"], {}).items():
                    value: Any = params["arguments"]
                    for key in path:
                        value = value.get(key) if isinstance(value, dict) else None
                    if isinstance(value, (str, int)):
                        h[f"Mcp-Param-{mark}"] = header_value(value)
        return h

    async def _target(self, url: str) -> Target:
        """Resolve a URL once per origin, check it, and keep the checked address: every request
        to that origin connects to it (a second DNS answer is never consulted)."""
        try:
            key = origin_of(url)
            tgt = self._targets.get(key)
            if tgt is None:
                tgt = await resolve_target(url, allow_private=self.allow_private)
                self._targets[key] = tgt
            return tgt
        except UrlNotAllowedError as e:
            raise McpError(f"MCP server url not allowed: {e}") from e

    async def _pinned(self, url: str, headers: dict) -> tuple[str, dict, dict]:
        pinned, extra, ext = pin_request(await self._target(url), url)
        return pinned, {**headers, **extra}, ext

    def _http(self) -> httpx.AsyncClient:
        if self._client is None:
            raise McpError("MCP connection is closed")
        return self._client

    async def _call(self, method: str, url: str, *, headers: dict, **kw):
        """One request whose answer is only a status (notification, DELETE, legacy POST): the body is
        never read, so a hostile server cannot make us buffer it."""
        ctx = await self._open(method, url, headers=headers, **kw)
        async with ctx as r:
            return SimpleNamespace(status_code=r.status_code, headers=r.headers)

    async def _open(self, method: str, url: str, *, headers: dict, **kw):
        pinned, hdrs, ext = await self._pinned(url, headers)
        return private_stream(
            self._http().stream(method, pinned, headers=hdrs, extensions=ext, **kw)
        )

    async def _notify(self, method: str, params: dict):
        body = {"jsonrpc": "2.0", "method": method, "params": params}
        with contextlib.suppress(httpx.HTTPError):  # notifications are best-effort
            await self._call(
                "POST",
                self._legacy_post or self.url,
                json=body,
                headers=await self._hdr(),
                timeout=self.timeout,
            )

    async def _cancel_pending(self, rid: int, method: str) -> None:
        # 2026 HTTP closes its per-request stream to cancel; earlier versions need the notification.
        # initialize cannot be cancelled. Never let an unavailable server hold up cancellation.
        if method == "initialize" or self.stateless:
            return
        with contextlib.suppress(Exception):
            async with asyncio.timeout(1.0):
                await self._notify(
                    "notifications/cancelled",
                    {
                        "requestId": rid,
                        "reason": "The caller cancelled or timed out",
                    },
                )

    async def _request(self, method: str, params: dict):
        try:
            async with asyncio.timeout(self.timeout):
                return complete_result(await self._exchange(method, params))
        except TimeoutError as e:
            raise McpError(
                f"MCP {method} timed out after {self.timeout:g}s", uncertain=True
            ) from e
        except httpx.HTTPError as e:
            self.connected = False
            self._targets.clear()
            raise McpError(
                f"MCP {method} failed: {type(e).__name__}: {e}",
                uncertain=not isinstance(e, _NOT_SENT),
            ) from e

    async def _exchange(self, method: str, params: dict):
        """One request and its answer. It is sent again only after an answer that says it was not taken: no connection,
        refused credentials that could be renewed, a session the server no longer knows. Once for each."""
        connected = signed_in = renewed = False
        while True:
            if method != "initialize" and self._session_lock.locked():
                async with self._session_lock:  # a new session is being opened
                    pass
            sid = self._sid
            self._id += 1
            rid = self._id
            if self.stateless:
                params = {**params, "_meta": stateless_meta(self.version or "")}
            body = {"jsonrpc": "2.0", "id": rid, "method": method, "params": params}
            try:
                if self._legacy_post:
                    return await self._legacy_request(rid, body)
                return await self._post_request(rid, body)
            except _NOT_SENT:
                self._targets.clear()  # the name may have a new address
                if connected:
                    raise
                connected = True
            except (asyncio.CancelledError, httpx.TimeoutException):
                await self._cancel_pending(rid, method)
                raise
            except McpError as e:
                if e.uncertain and e.status is None:
                    self.connected = False
                    self._targets.clear()
                if e.status == 401 and self.auth and not signed_in:
                    signed_in = True
                    if await self.auth.refused(e):
                        continue
                if e.status == 404 and sid and method != "initialize" and not renewed:
                    renewed = True
                    async with self._session_lock:
                        if self._sid == sid:
                            await self._open_session()
                    continue
                raise

    async def _side_message(self, msg: Any) -> None:
        """What a server may send beside the answer: a changed tool list, or a request of its own. Nothing was offered
        to it, so only ``ping`` gets a result; without an answer some servers wait."""
        if not isinstance(msg, dict) or not isinstance(msg.get("method"), str):
            return
        if msg["method"] == "notifications/tools/list_changed":
            self.tools_changed = True
        if msg.get("id") is None or self.stateless:
            return
        answer: dict[str, Any] = {"jsonrpc": "2.0", "id": msg["id"]}
        if msg["method"] == "ping":
            answer["result"] = {}
        else:
            answer["error"] = {"code": -32601, "message": "Method not found"}
        with contextlib.suppress(httpx.HTTPError, McpError):
            await self._call(
                "POST",
                self._legacy_post or self.url,
                json=answer,
                headers=await self._hdr(),
                timeout=self.timeout,
            )

    def _too_large(self) -> McpError:
        return McpError(f"MCP reply too large (over {self.max_bytes} bytes)")

    async def _post_request(self, rid: int, body: dict):
        ctx = await self._open(
            "POST", self.url, json=body, headers=await self._hdr(body)
        )
        async with ctx as r:
            if r.status_code >= 400:
                raise await self._http_error(r, body["method"])
            if 300 <= r.status_code < 400:
                raise McpError(
                    f"MCP server redirected (HTTP {r.status_code}); not followed",
                    status=r.status_code,
                )
            if r.headers.get("mcp-session-id") and not self.stateless:
                self._sid = r.headers["mcp-session-id"]
            if "text/event-stream" not in r.headers.get("content-type", "").lower():
                try:
                    msg = json.loads(await self._body(r))
                except ValueError as e:
                    raise McpError("MCP server returned a non-JSON reply") from e
                for m in msg if isinstance(msg, list) else [msg]:
                    hit = _reply_for(m, rid)
                    if hit is not None:
                        return _unwrap(hit)
                raise McpError("MCP reply does not answer the request id")
            hit, last_id, retry = await self._read_stream(r, rid)
        while hit is None and last_id and not self.stateless:
            # the server ended the stream to free the connection; it goes on after the last event
            await asyncio.sleep(retry)
            before = last_id
            ctx = await self._open(
                "GET",
                self.url,
                headers={**await self._hdr(), "Last-Event-ID": last_id},
            )
            async with ctx as r:
                if r.status_code != 200:
                    break
                hit, last_id, retry = await self._read_stream(r, rid)
            last_id = last_id or before
        if hit is None:
            raise McpError(
                "MCP server closed the stream without a response", uncertain=True
            )
        return _unwrap(hit)

    async def _body(self, r) -> bytes:
        raw = bytearray()
        # decoded bytes: a gzip bomb counts expanded
        async for chunk in r.aiter_bytes():
            raw += chunk
            if len(raw) > self.max_bytes:
                raise self._too_large()
        return bytes(raw)

    async def _http_error(self, r, method: str) -> Exception:
        """What an HTTP error means: its status, the JSON-RPC error in its body if there is one, and what the server
        asks for in ``WWW-Authenticate``."""
        err: dict = {}
        with contextlib.suppress(ValueError, McpError, httpx.HTTPError):
            msg = json.loads(await self._body(r))
            if isinstance(msg, dict) and isinstance(msg.get("error"), dict):
                err = msg["error"]
        code = err.get("code") if type(err.get("code")) is int else None
        if method == "initialize" and r.status_code in (404, 405):
            return _NeedsLegacyError(answered=code is not None)
        if r.status_code in (401, 403):
            text = f"MCP server refused authorization (HTTP {r.status_code})"
        else:
            text = f"MCP server returned HTTP {r.status_code}"
            if code is not None:
                text += f": {str(err.get('message', ''))[:300]}"
        return McpError(
            text,
            code if code is not None else r.status_code,
            status=r.status_code,
            www_authenticate=r.headers.get("www-authenticate"),
            data=err.get("data"),
            uncertain=r.status_code >= 500,
        )

    async def _read_stream(self, r, rid: int) -> tuple[dict | None, str, float]:
        """(the reply to ``rid`` or None, the last event id, seconds to wait before resuming)."""
        framer = SSEFramer()
        last_id, retry, own = "", 1.0, 0

        async def look(frame) -> dict | None:
            nonlocal last_id, retry, own
            if len(frame.raw) > self.max_bytes:
                raise self._too_large()
            last_id = _frame_field(frame, b"id") or last_id
            wait = _frame_field(frame, b"retry")
            if wait and wait.isdigit():
                retry = min(int(wait[:9]) / 1000, 30.0)
            for msg in _frame_messages(frame):
                hit = _reply_for(msg, rid)
                if hit is not None:
                    return hit
                own += 1
                if own <= _SIDE_MESSAGES:
                    await self._side_message(msg)
            return None

        async for chunk in r.aiter_text():
            for frame in framer.feed(chunk):
                hit = await look(frame)
                if hit is not None:
                    return hit, last_id, retry
            if framer.pending_len > self.max_bytes:
                raise self._too_large()
        tail = framer.finish()
        return (await look(tail) if tail else None), last_id, retry

    # ── legacy HTTP+SSE ──────────────────────────────────────────────────────
    async def _open_legacy(self):
        ready: asyncio.Future = asyncio.get_running_loop().create_future()
        side: list[
            asyncio.Future
        ] = []  # answers under way, kept so they are not collected

        def handle(frame):
            ev, payload = frame.event, frame.data.strip()
            if ev == "endpoint" and not ready.done():
                ready.set_result(payload)
            elif payload:
                with contextlib.suppress(ValueError):
                    m = json.loads(payload)
                    if isinstance(m, dict) and "method" in m:
                        side.append(asyncio.ensure_future(self._side_message(m)))
                        del side[:-_SIDE_MESSAGES]
                        return
                    rid = m.get("id") if isinstance(m, dict) else None
                    fut = (
                        self._legacy_waiters.pop(rid, None)
                        if type(rid) is int
                        else None
                    )
                    if fut and not fut.done():
                        fut.set_result(m)

        async def reader():
            err: McpError | None = None
            try:
                ctx = await self._open(
                    "GET",
                    self.url,
                    headers={**await self._hdr(), "Accept": "text/event-stream"},
                    timeout=None,
                )
                async with ctx as r:
                    if r.status_code >= 400:
                        raise McpError(
                            f"MCP SSE endpoint returned HTTP {r.status_code}",
                            status=r.status_code,
                            www_authenticate=r.headers.get("www-authenticate"),
                        )
                    framer = SSEFramer()
                    async for chunk in r.aiter_text():
                        for frame in framer.feed(chunk):
                            if len(frame.raw) > self.max_bytes:
                                raise self._too_large()
                            handle(frame)
                        if framer.pending_len > self.max_bytes:
                            raise self._too_large()
            except McpError as e:
                err = e
            except Exception as e:  # noqa: BLE001
                err = McpError(f"MCP SSE stream failed: {e}")
            # reached on normal EOF too (a cancelled reader skips this): nobody may wait forever
            err = err or McpError("MCP SSE stream closed", uncertain=True)
            if not ready.done():
                ready.set_exception(err)
            for fut in list(self._legacy_waiters.values()):
                if not fut.done():
                    fut.set_exception(err)

        self._legacy_task = asyncio.create_task(reader())
        try:
            payload = await asyncio.wait_for(ready, self.timeout)
        except TimeoutError as e:
            raise McpError("MCP SSE server sent no endpoint event") from e
        try:
            endpoint = join_url(self.url, payload)
        except UrlNotAllowedError as e:
            raise McpError(f"MCP SSE endpoint not allowed: {e}") from e
        # the legacy transport POSTs where the server says; credentials are bound to the origin
        # that was configured, so another origin (or port, or scheme) is refused outright
        if not same_origin(self.url, endpoint):
            raise McpError(
                "MCP SSE endpoint is on a different origin than the server url"
            )
        await self._target(endpoint)
        self._legacy_post = endpoint

    async def _legacy_request(self, rid: int, body: dict):
        fut = asyncio.get_running_loop().create_future()
        self._legacy_waiters[rid] = fut
        try:
            if self._legacy_task is None or self._legacy_task.done():
                raise McpError("MCP SSE stream closed")
            if self._legacy_post is None:
                raise McpError("MCP SSE endpoint not announced")
            r = await self._call(
                "POST",
                self._legacy_post,
                json=body,
                headers=await self._hdr(),
                timeout=self.timeout,
            )
            if r.status_code >= 400:
                raise McpError(
                    f"MCP server returned HTTP {r.status_code}",
                    r.status_code,
                    status=r.status_code,
                    www_authenticate=r.headers.get("www-authenticate"),
                    uncertain=r.status_code >= 500,
                )
            msg = await fut  # bounded by the caller's deadline; EOF/errors resolve it
        finally:
            self._legacy_waiters.pop(rid, None)
        hit = _reply_for(msg, rid)
        if hit is None:
            raise McpError("MCP reply does not answer the request id")
        return _unwrap(hit)


class _NeedsLegacyError(Exception):
    """``initialize`` met a 404 or 405. ``answered``: with a JSON-RPC error, so there is an MCP server behind it."""

    def __init__(self, answered: bool = False):
        super().__init__()
        self.answered = answered
