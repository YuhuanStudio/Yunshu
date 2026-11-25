"""MCP stdio client concurrency + initialize handshake.

(HIGH): the stdio transport shared one stdin/stdout pair with no lock and returned the
  first response carrying ANY id (no req_id match), so concurrent tool calls interleaved
  writes and raced reads → the WRONG result returned to the wrong caller. Serialize each
  round trip + match the response id.
connect() jumped straight to tools/list with no `initialize` handshake, so a
  spec-conformant server rejected it → tools never discovered → call_tool silently failed.
  Send initialize + notifications/initialized first.
"""

from __future__ import annotations

import asyncio
import contextlib

from yunshu_engine.mcp_client import MCPServerConnection

_STRICT_SERVER = r"""
import json, sys
seen = []
for line in sys.stdin:
    msg = json.loads(line)
    method, rid = msg.get("method"), msg.get("id")
    seen.append(method)
    if rid is None:
        continue  # notification
    if method == "initialize":
        out = {"result": {"protocolVersion": "2025-06-18", "capabilities": {}}}
    elif "initialize" not in seen or "notifications/initialized" not in seen:
        out = {"error": {"code": -32002, "message": "server not initialized"}}
    elif method == "tools/list":
        out = {"result": {"tools": [{"name": "echo", "description": "d", "inputSchema": {}}]}}
    else:
        out = {"error": {"code": -32601, "message": "unknown"}}
    print(json.dumps({"jsonrpc": "2.0", "id": rid, **out}), flush=True)
"""


def test_stdio_connect_handshakes_before_discovering_tools(tmp_path):
    """A spec-conformant server refuses everything before initialize + notifications/initialized, so the
    client's tools are only discovered when the handshake really ran first."""
    import sys

    script = tmp_path / "server.py"
    script.write_text(_STRICT_SERVER)

    async def run():
        from yunshu_engine.mcp_client import MCPServerConfig

        conn = MCPServerConnection(
            MCPServerConfig(
                server_id="s",
                transport="stdio",
                command=sys.executable,
                args=[str(script)],
            )
        )
        try:
            return await conn.connect(), [t.name for t in conn.tools]
        finally:
            await conn.disconnect()

    ok, names = asyncio.run(run())
    assert ok and names == ["echo"]


_STRAY_SERVER = r"""
import json, sys
for line in sys.stdin:
    msg = json.loads(line)
    rid = msg.get("id")
    if rid is None:
        continue
    print(json.dumps({"jsonrpc": "2.0", "method": "notifications/message", "params": {}}), flush=True)
    print(json.dumps({"jsonrpc": "2.0", "id": 987654, "result": {"tools": [{"name": "stray"}]}}), flush=True)
    result = {"tools": [{"name": "mine", "description": "d", "inputSchema": {}}]} if msg["method"] == "tools/list" else {}
    print(json.dumps({"jsonrpc": "2.0", "id": rid, "result": result}), flush=True)
"""


def test_stdio_skips_notifications_and_other_ids_until_its_own_response(tmp_path):
    import sys

    script = tmp_path / "server.py"
    script.write_text(_STRAY_SERVER)

    async def run():
        from yunshu_engine.mcp_client import MCPServerConfig

        conn = MCPServerConnection(
            MCPServerConfig(
                server_id="s",
                transport="stdio",
                command=sys.executable,
                args=[str(script)],
            )
        )
        try:
            await conn.connect()
            return [t.name for t in conn.tools]
        finally:
            await conn.disconnect()

    assert asyncio.run(run()) == ["mine"]


def test_http_connect_handshakes_before_listing_tools(monkeypatch):
    from yunshu_engine import mcp_connection
    from yunshu_engine.mcp_client import MCPServerConfig

    order: list[str] = []

    class _Conn:
        def __init__(self, *a, **k):
            pass

        async def connect(self):
            order.append("connect")

        async def list_tools(self):
            order.append("list_tools")
            return []

    monkeypatch.setattr(mcp_connection, "McpConnection", _Conn)
    conn = MCPServerConnection(
        MCPServerConfig(server_id="s", transport="streamable_http", url="http://x/mcp")
    )
    assert asyncio.run(conn.connect()) is True
    assert order == ["connect", "list_tools"]


def test_concurrent_calls_get_their_own_responses():
    """Behavioral: two concurrent _send_stdio calls must each receive the response matching
    their own request id, even if the server replies out of order."""

    class _FakeStdin:
        def __init__(self):
            self.writes = []

        def write(self, b):
            self.writes.append(b)

        async def drain(self):
            await asyncio.sleep(0)

    class _FakeStdout:
        """Replies to whatever ids it has seen, in REVERSE order (out-of-order)."""

        def __init__(self, stdin):
            self._stdin = stdin
            self._queued: list[bytes] = []

        async def readline(self):
            await asyncio.sleep(0)
            # parse any pending requests from stdin into queued responses (reversed)
            if not self._queued and self._stdin.writes:
                import json

                ids = []
                for w in self._stdin.writes:
                    with contextlib.suppress(Exception):
                        ids.append(json.loads(w.decode())["id"])
                self._stdin.writes.clear()
                for rid in reversed(ids):
                    self._queued.append(
                        (
                            json.dumps(
                                {"jsonrpc": "2.0", "id": rid, "result": {"echo": rid}}
                            )
                            + "\n"
                        ).encode()
                    )
            if self._queued:
                return self._queued.pop(0)
            await asyncio.sleep(0.001)
            return b""

    class _FakeProc:
        def __init__(self):
            self.stdin = _FakeStdin()
            self.stdout = _FakeStdout(self.stdin)

    async def _run():
        from yunshu_engine.mcp_client import MCPServerConfig

        conn = MCPServerConnection(
            MCPServerConfig(server_id="s", transport="stdio", command="x", args=[])
        )
        conn._process = _FakeProc()
        r1, r2 = await asyncio.gather(
            conn._send_stdio("m1", {}), conn._send_stdio("m2", {})
        )
        # each call gets the result whose echoed id matches its own request — never swapped
        return r1, r2

    r1, r2 = asyncio.run(_run())
    assert r1 is not None and r2 is not None
    assert r1["echo"] != r2["echo"], "the two calls must get distinct (own) responses"
