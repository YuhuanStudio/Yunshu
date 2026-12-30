"""What the MCP server (``/v1/mcp``) needs of the protocol besides its methods.

Two generations are served side by side: versions with an ``initialize`` handshake (``2024-11-05`` to
``2025-11-25``, with ``Mcp-Session-Id`` from ``2025-03-26``) and ``2026-07-28``, where every request names its
version in ``_meta`` and in headers and there is no session.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import threading
import uuid
from collections import OrderedDict
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

HANDSHAKE_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
STATELESS_VERSIONS = ("2026-07-28",)
ALL_VERSIONS = STATELESS_VERSIONS + HANDSHAKE_VERSIONS


class Wire:
    """Names and codes the specification fixes."""

    SESSION_HEADER = "mcp-session-id"
    META = "io.modelcontextprotocol/"
    HEADER_MISMATCH = -32020
    UNSUPPORTED_VERSION = -32022


# the HTTP status the 2026-07-28 transport gives an error code; others stay 200
STATELESS_STATUS = {
    -32700: 400,
    -32600: 400,
    -32601: 404,
    -32602: 400,
    Wire.HEADER_MISMATCH: 400,
    Wire.UNSUPPORTED_VERSION: 400,
}

_NAMED = {"tools/call": "name", "prompts/get": "name", "resources/read": "uri"}


def handshake_version(requested: Any) -> str:
    """The version to answer ``initialize`` with: the asked one when served, else the newest with a handshake.

    A version nobody serves is answered with a handshake version rather than refused, and a client is
    sent back through ``initialize`` instead of a modern request first. That is deliberate: the four
    handshake generations are the ones in the field, and an ``initialize`` that refuses would leave a
    client with a version typo and no way to learn what is served. ``2026-07-28`` asks the other way
    round — ``server/discover`` names every version, and a client of that generation never needs a
    handshake — so both orders are served, and which one a caller gets is decided by the version it
    names (see ``is_stateless``). Refusing an unserved version to a 2026-07-28 caller is
    ``stateless_refusal`` below."""
    if requested is None:
        return "2024-11-05"  # what a client that names none always got
    if requested in HANDSHAKE_VERSIONS:
        return str(requested)
    return HANDSHAKE_VERSIONS[0]


def is_stateless(body: dict, header_version: str | None) -> bool:
    """Whether this message follows the per-request (2026-07-28) generation."""
    params = body.get("params")
    meta = params.get("_meta") if isinstance(params, dict) else None
    if isinstance(meta, dict) and f"{Wire.META}protocolVersion" in meta:
        return True
    if body.get("method") == "initialize":
        return False
    return bool(header_version) and header_version not in HANDSHAKE_VERSIONS


def _decoded(value: str | None) -> str | None:
    """A header value, undoing the base64 form for values that are not plain ASCII."""
    if value is None or not (value.startswith("=?base64?") and value.endswith("?=")):
        return value
    try:
        return base64.b64decode(value[9:-2], validate=True).decode()
    except (binascii.Error, UnicodeDecodeError):
        return None


def stateless_refusal(body: dict, headers: Any) -> tuple[int, str, Any] | None:
    """``(code, message, data)`` when a 2026-07-28 request does not carry what it must, in the order the
    specification checks it."""
    params = body.get("params")
    meta = params.get("_meta") if isinstance(params, dict) else None
    required = (f"{Wire.META}protocolVersion", f"{Wire.META}clientCapabilities")
    if not isinstance(params, dict) or not isinstance(meta, dict):
        return -32602, f"params._meta must carry {' and '.join(required)}", None
    if missing := [k for k in required if k not in meta]:
        return -32602, f"params._meta is missing {', '.join(missing)}", None
    version = meta[required[0]]
    method = body.get("method")
    if headers.get("mcp-protocol-version") != version:
        return (
            Wire.HEADER_MISMATCH,
            "MCP-Protocol-Version does not match the body",
            None,
        )
    if headers.get("mcp-method") != method:
        return Wire.HEADER_MISMATCH, "Mcp-Method does not match the body", None
    key = _NAMED.get(str(method))
    if key and params.get(key) is not None:
        if _decoded(headers.get("mcp-name")) != params[key]:
            return Wire.HEADER_MISMATCH, f"Mcp-Name does not match params.{key}", None
    if version not in STATELESS_VERSIONS:
        data = {"supported": list(ALL_VERSIONS), "requested": version}
        return Wire.UNSUPPORTED_VERSION, "Unsupported protocol version", data
    return None


class Sessions:
    """Handshake-era sessions, each bound to the key that opened it. The oldest is dropped past ``limit``; its
    client gets 404 and, as the specification says, initializes again."""

    def __init__(self, limit: int = 1024):
        self._limit = limit
        self._items: OrderedDict[str, str] = OrderedDict()

    def open(self, owner: str) -> str:
        sid = uuid.uuid4().hex
        self._items[sid] = owner
        while len(self._items) > self._limit:
            self._items.popitem(last=False)
        return sid

    def holds(self, sid: str, owner: str) -> bool:
        if self._items.get(sid) != owner:
            return False
        self._items.move_to_end(sid)
        return True

    def close(self, sid: str) -> None:
        self._items.pop(sid, None)


class InFlight:
    """The running requests a ``notifications/cancelled`` can stop: only the same key in the same session."""

    def __init__(self) -> None:
        self._items: dict[
            tuple[str, str | None, str], list[tuple[asyncio.Task, threading.Event]]
        ] = {}

    @staticmethod
    def _key(
        owner: str, session: str | None, request_id: Any
    ) -> tuple[str, str | None, str]:
        return owner, session, json.dumps(request_id)  # 1 and "1" are different ids

    def add(
        self,
        owner: str,
        session: str | None,
        request_id: Any,
        task: asyncio.Task,
        event: threading.Event,
    ) -> Callable[[], None]:
        key = self._key(owner, session, request_id)
        entry = (task, event)
        self._items.setdefault(key, []).append(entry)

        def remove(_task: Any = None) -> None:
            entries = self._items.get(key, [])
            if entry in entries:
                entries.remove(entry)
            if not entries:
                self._items.pop(key, None)

        task.add_done_callback(remove)
        return remove

    def cancel(self, owner: str, session: str | None, request_id: Any) -> None:
        entries = self._items.get(self._key(owner, session, request_id), [])
        # without a session, two clients of one key can use the same id: stop nothing rather than the wrong one
        if len(entries) == 1:
            task, event = entries[0]
            event.set()
            task.cancel()

    def cancel_session(self, owner: str, session: str) -> None:
        for (o, s, _), entries in list(self._items.items()):
            if (o, s) == (owner, session):
                for task, event in list(entries):
                    event.set()
                    task.cancel()


def progress_message(token: Any, ticks: int, seconds: float) -> dict:
    """``progress`` must grow with every notification; how long the whole takes is not known."""
    return {
        "jsonrpc": "2.0",
        "method": "notifications/progress",
        "params": {
            "progressToken": token,
            "progress": ticks,
            "message": f"running, {seconds:.0f} s",
        },
    }


def _event(message: dict) -> str:
    return f"event: message\ndata: {json.dumps(message)}\n\n"


async def answer_stream(
    task: asyncio.Task,
    cancel: threading.Event,
    *,
    token: Any,
    every_s: float,
    result: Callable[[asyncio.Task], Awaitable[dict]],
) -> AsyncIterator[str]:
    """One request's SSE answer: progress (or a comment that keeps the connection) while it runs, then the
    response. A cancelled request ends without one; a client that leaves stops the work."""
    loop = asyncio.get_running_loop()
    start = loop.time()
    ticks = 0
    try:
        while True:
            if token is None:
                yield ": running\n\n"
            else:
                yield _event(progress_message(token, ticks, loop.time() - start))
                ticks += 1
            done, _ = await asyncio.wait({task}, timeout=every_s)
            if done:
                break
        if not task.cancelled():
            yield _event(await result(task))
    finally:
        if not task.done():
            cancel.set()
            task.cancel()
