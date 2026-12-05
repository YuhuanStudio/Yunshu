"""An MCP SSE reply split over many chunks is scanned once, not once per chunk (the buffer used to be re-joined and re-scanned)."""

import json

import httpx
import pytest

from tests.support.network_policy_support import fake_dns  # noqa: F401,F811
from yunshu_engine import mcp_connection
from yunshu_engine.mcp_connection import McpConnection, McpError
from yunshu_engine.sse_frames import SSEFramer


class _Chunks(httpx.AsyncByteStream):
    def __init__(self, body: bytes, size: int):
        self._parts = [body[i : i + size] for i in range(0, len(body), size)]

    async def __aiter__(self):
        for p in self._parts:
            yield p


def _body(pad: int) -> bytes:
    note = 'data: {"jsonrpc":"2.0","method":"notifications/message"}\r\n\r\n'
    ok = {
        "jsonrpc": "2.0",
        "id": 1,
        "result": {"serverInfo": {"name": "s", "pad": "x" * pad}},
    }
    return (note * 50 + f"data: {json.dumps(ok)}\r\n\r\n").encode()


def _conn(body: bytes, size: int, **kw):
    def handler(req):
        if "id" not in json.loads(req.content or b"{}"):
            return httpx.Response(202)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_Chunks(body, size),
        )

    return McpConnection(
        "https://example.com/mcp",
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        timeout=20,
        **kw,
    )


async def test_big_reply_in_many_chunks_is_scanned_linearly(monkeypatch):
    fake_dns(monkeypatch, "93.184.216.34")
    scanned = []

    class Witness(SSEFramer):
        def __init__(self):
            super().__init__()
            scanned.append(self)

    monkeypatch.setattr(mcp_connection, "SSEFramer", Witness)
    body = _body(256 * 1024)
    for size in (4096, 1024, 256):  # n / 4n / 16n chunks of one frame
        scanned.clear()
        c = _conn(body, size, allow_private=False)
        await c.connect()
        assert c.server_info["name"] == "s" and len(c.server_info["pad"]) == 256 * 1024
        n = len(body) // size + 1
        # old: chunks * frame bytes
        assert sum(f.scanned for f in scanned) <= len(body) + 2 * n + 4


async def test_oversized_unterminated_event_is_refused(monkeypatch):
    fake_dns(monkeypatch, "93.184.216.34")
    c = _conn(b"data: " + b"x" * 5000, 512, allow_private=False, max_bytes=2048)
    with pytest.raises(McpError, match="too large"):
        await c.connect()
