"""A stdio MCP server that dies is started again on the next call; one that ignores SIGTERM is killed."""

import asyncio
import os
import sys
import time

import pytest

from yunshu_engine import mcp_client
from yunshu_engine.mcp_client import (
    MCPCallError,
    MCPClientManager,
    MCPServerConfig,
    MCPServerConnection,
)

SERVER = r"""
import json, os, signal, subprocess, sys, time
if "stubborn" in sys.argv:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
if "child" in sys.argv:
    kid = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    open(sys.argv[-1], "w").write(str(kid.pid))
for line in sys.stdin:
    msg = json.loads(line)
    if "id" not in msg:
        continue
    method = msg["method"]
    if method == "tools/call":
        if msg["params"]["name"] == "crash":
            sys.exit(1)
        result = {"content": [{"type": "text", "text": str(os.getpid())}]}
    elif method == "tools/list":
        result = {"tools": [{"name": "pid"}, {"name": "crash"}]}
    else:
        result = {}
    print(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": result}), flush=True)
while "stubborn" in sys.argv:
    time.sleep(1)
"""


@pytest.fixture
def server(tmp_path):
    path = tmp_path / "server.py"
    path.write_text(SERVER)

    def config(*args):
        return MCPServerConfig("s", command=sys.executable, args=[str(path), *args])

    return config


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _pid(result) -> int:
    return int(result["content"][0]["text"])


async def test_a_dead_server_is_started_again(server):
    conn = MCPServerConnection(server())
    assert await conn.connect()
    first = _pid(await conn.call_tool("pid", {}))
    with pytest.raises(MCPCallError):
        await conn.call_tool("crash", {})
    assert not conn.is_connected
    assert [t.name for t in conn.tools] == ["pid", "crash"]
    assert _pid(await conn.call_tool("pid", {})) != first
    assert conn.is_connected and len(conn.tools) == 2
    await conn.disconnect()


async def test_restarts_are_spaced_and_fail_as_tool_errors(server, monkeypatch):
    conn = MCPServerConnection(server())
    assert await conn.connect()
    os.kill(_pid(await conn.call_tool("pid", {})), 9)
    await conn._process.wait()
    conn.config.command = "/nonexistent-mcp-server"
    starts = []
    real = conn._connect_stdio

    async def counted():
        starts.append(1)
        return await real()

    monkeypatch.setattr(conn, "_connect_stdio", counted)
    for _ in range(3):
        with pytest.raises(MCPCallError):
            await conn.call_tool("pid", {})
    assert len(starts) == 1
    await conn.disconnect()


async def test_disconnect_kills_a_stubborn_server_and_its_children(
    server, tmp_path, monkeypatch
):
    monkeypatch.setattr(mcp_client, "_STOP_GRACE_S", 0.5)
    kid_file = tmp_path / "kid"
    conn = MCPServerConnection(server("stubborn", "child", str(kid_file)))
    assert await conn.connect()
    parent = conn._process.pid
    start = time.monotonic()
    await asyncio.wait_for(conn.disconnect(), 8)
    assert time.monotonic() - start < 5
    kid = int(kid_file.read_text())
    for _ in range(100):
        if not (_alive(parent) or _alive(kid)):
            break
        await asyncio.sleep(0.02)
    assert not _alive(parent) and not _alive(kid)


async def test_servers_are_stopped_together(server, monkeypatch):
    monkeypatch.setattr(mcp_client, "_STOP_GRACE_S", 1.0)
    manager = MCPClientManager()
    for i in range(3):
        conn = MCPServerConnection(server("stubborn"))
        assert await conn.connect()
        manager._servers[str(i)] = conn
    start = time.monotonic()
    await manager.disconnect_all()
    assert time.monotonic() - start < 2.5
