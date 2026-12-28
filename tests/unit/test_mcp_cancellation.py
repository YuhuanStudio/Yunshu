"""Cancellation reaches the server, and a failed HTTP transport is replaced before the next call."""

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest

from yunshu_engine.mcp_client import MCPCallError, MCPServerConfig, MCPServerConnection
from yunshu_engine.mcp_connection import McpConnection, McpError

pytestmark = pytest.mark.asyncio


class HttpPeer:
    def __init__(self):
        self.messages = []
        self.started = asyncio.Event()
        self.fail = False
        self.hang = True
        self.client = httpx.AsyncClient(transport=httpx.MockTransport(self.handle))

    async def handle(self, request):
        msg = json.loads(request.content) if request.content else {}
        self.messages.append(msg)
        method = msg.get("method")
        if "id" not in msg:
            return httpx.Response(202)
        if method == "initialize":
            result = {"protocolVersion": "2025-11-25"}
        elif method == "tools/list":
            result = {"tools": [{"name": "run"}]}
        else:
            self.started.set()
            if self.fail:
                raise httpx.ReadError("connection lost")
            if self.hang:
                await asyncio.Event().wait()
            result = {"content": [{"type": "text", "text": "ok"}]}
        return httpx.Response(
            200, json={"jsonrpc": "2.0", "id": msg["id"], "result": result}
        )

    def connection(self, **kw):
        return McpConnection(
            "http://127.0.0.1:9/mcp",
            allow_private=True,
            client=self.client,
            timeout=0.05,
            **kw,
        )

    def of(self, method):
        return [m for m in self.messages if m.get("method") == method]


@pytest.mark.parametrize("timeout", [False, True])
@pytest.mark.parametrize("modern", [False, True])
async def test_http_cancels_only_the_pending_request_in_the_versions_way(
    timeout, modern
):
    peer = HttpPeer()
    try:
        async with peer.connection() as conn:
            if modern:
                conn.version = "2026-07-28"
            task = asyncio.create_task(conn.call_tool("run", {}))
            await peer.started.wait()
            if not timeout:
                task.cancel()
            with pytest.raises(McpError if timeout else asyncio.CancelledError):
                await task
            calls = peer.of("tools/call")
            cancellations = peer.of("notifications/cancelled")
            assert len(calls) == 1
            assert len(cancellations) == (0 if modern else 1)
            if cancellations:
                assert cancellations[0]["params"]["requestId"] == calls[0]["id"]
    finally:
        await peer.client.aclose()


async def test_http_initialize_is_never_cancelled():
    peer = HttpPeer()

    async def hang(request):
        peer.messages.append(json.loads(request.content))
        await asyncio.Event().wait()

    await peer.client.aclose()
    peer.client = httpx.AsyncClient(transport=httpx.MockTransport(hang))
    try:
        with pytest.raises(McpError, match="timed out"):
            await peer.connection().connect()
        assert peer.of("notifications/cancelled") == []
    finally:
        await peer.client.aclose()


async def test_failed_http_is_disconnected_and_next_call_reopens_without_replaying(
    monkeypatch,
):
    from yunshu_engine import mcp_connection

    peer = HttpPeer()

    def factory(*args, **kwargs):
        return peer.connection()

    monkeypatch.setattr(mcp_connection, "McpConnection", factory)
    conn = MCPServerConnection(
        MCPServerConfig("s", transport="streamable_http", url="http://127.0.0.1:9/mcp")
    )
    try:
        assert await conn.connect()
        peer.fail = True
        with pytest.raises(MCPCallError) as error:
            await conn.call_tool("run", {})
        assert error.value.uncertain
        assert not conn.is_connected and conn.state == "failed"
        assert len(peer.of("tools/call")) == 1
        peer.fail, peer.hang = False, False
        result = await conn.call_tool("run", {})
        assert result["content"][0]["text"] == "ok"
        assert conn.is_connected
        assert len(peer.of("initialize")) == 2 and len(peer.of("tools/call")) == 2
    finally:
        await conn.disconnect()
        await peer.client.aclose()


class PipePeer:
    def __init__(self):
        self.messages = []
        self.sent = asyncio.Event()
        self.stdout = asyncio.StreamReader()

    def write(self, data):
        self.messages.append(json.loads(data))
        self.sent.set()

    async def drain(self):
        pass

    def connection(self):
        conn = MCPServerConnection(MCPServerConfig("s", timeout=0.03))
        conn._process = SimpleNamespace(stdin=self, stdout=self.stdout)
        return conn


@pytest.mark.parametrize("timeout", [False, True])
@pytest.mark.parametrize("stateless", [False, True])
async def test_stdio_timeout_and_cancel_notify_and_ignore_a_late_answer(
    timeout, stateless
):
    peer = PipePeer()
    conn = peer.connection()
    if stateless:
        conn._stateless = "2026-07-28"
    task = asyncio.create_task(
        conn._send_stdio("tools/call", {"name": "run"}, strict=True)
    )
    await peer.sent.wait()
    if not timeout:
        task.cancel()
    with pytest.raises(MCPCallError if timeout else asyncio.CancelledError):
        await task
    call, cancel = peer.messages
    assert cancel["method"] == "notifications/cancelled"
    assert cancel["params"]["requestId"] == call["id"]
    # This server ignored the cancellation; its late response must not answer the next call.
    peer.stdout.feed_data(
        (json.dumps({"id": call["id"], "result": {"wrong": True}}) + "\n").encode()
    )
    peer.sent.clear()
    task = asyncio.create_task(conn._send_stdio("tools/list", {}, strict=True))
    await peer.sent.wait()
    peer.stdout.feed_data(
        (
            json.dumps({"id": peer.messages[-1]["id"], "result": {"tools": []}}) + "\n"
        ).encode()
    )
    assert await task == {"tools": []}


async def test_stdio_cancel_waiting_for_the_pipe_never_cancels_an_unissued_request():
    peer = PipePeer()
    conn = peer.connection()
    async with conn._stdio_lock:
        task = asyncio.create_task(conn._send_stdio("tools/call", {}, strict=True))
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert peer.messages == []


async def test_stdio_initialize_is_never_cancelled():
    peer = PipePeer()
    with pytest.raises(MCPCallError, match="timed out"):
        await peer.connection()._send_stdio("initialize", {}, strict=True)
    assert [m["method"] for m in peer.messages] == ["initialize"]


async def test_cancelling_one_http_call_leaves_another_calls_id_alone():
    peer = HttpPeer()
    real_handle = peer.handle

    async def handle(request):
        msg = json.loads(request.content) if request.content else {}
        if msg.get("params", {}).get("arguments", {}).get("fast"):
            peer.messages.append(msg)
            return httpx.Response(
                200, json={"jsonrpc": "2.0", "id": msg["id"], "result": {"content": []}}
            )
        return await real_handle(request)

    await peer.client.aclose()
    peer.client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    try:
        async with peer.connection() as conn:
            slow = asyncio.create_task(conn.call_tool("run", {}))
            await peer.started.wait()
            assert (await conn.call_tool("run", {"fast": True})).content == []
            slow.cancel()
            with pytest.raises(asyncio.CancelledError):
                await slow
            first, second = peer.of("tools/call")
            (cancellation,) = peer.of("notifications/cancelled")
            assert cancellation["params"]["requestId"] == first["id"] != second["id"]
    finally:
        await peer.client.aclose()


async def test_stdio_cancellation_during_drain_still_notifies():
    peer = PipePeer()
    first = True

    async def drain():
        nonlocal first
        if first:
            first = False
            await asyncio.Event().wait()

    peer.drain = drain
    conn = peer.connection()
    task = asyncio.create_task(conn._send_stdio("tools/call", {}, strict=True))
    await peer.sent.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert peer.messages[1]["method"] == "notifications/cancelled"
    assert peer.messages[1]["params"]["requestId"] == peer.messages[0]["id"]
