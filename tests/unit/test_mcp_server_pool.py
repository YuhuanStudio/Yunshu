"""The operator's MCP servers: one reading of the configuration, no server holds up another or the engine, and a
request borrows them by name under the operator's limits."""

import asyncio
import json
import sys

import pytest

from tests.support.mcp_http import Answer, ScriptedMcp, ok, plain_server
from yunshu_engine import mcp_client
from yunshu_engine.mcp_client import (
    MCPCallError,
    MCPClientManager,
    init_mcp_client,
    parse_server,
    parse_servers,
)
from yunshu_engine.mcp_connection import McpError


@pytest.fixture
def serve():
    made = []

    def start(answer):
        made.append(ScriptedMcp(answer))
        return made[-1]

    yield start
    for s in made:
        s.stop()


@pytest.fixture
def pool(tmp_path):
    managers = []

    def start(servers):
        path = tmp_path / "mcp.json"
        path.write_text(json.dumps({"mcpServers": servers}))
        m = MCPClientManager()
        managers.append(m)
        m.start(str(path))
        return m

    yield start


async def until(check, seconds=5.0):
    for _ in range(int(seconds / 0.02)):
        if check():
            return
        await asyncio.sleep(0.02)
    raise AssertionError("it did not happen")


def state(m, name):
    return m.get_stats()["servers"][name]["state"]


# ── configuration ──


def test_a_configuration_of_today_reads_as_before():
    files, remote, off = parse_servers(
        {
            "files": {"command": "uvx", "args": ["a", "b"]},
            "remote": {
                "transport": "streamable_http",
                "url": "https://x.example/mcp",
                "headers": {"Authorization": "Bearer t"},
            },
            "off": {"transport": "sse", "url": "https://y.example", "enabled": False},
        }
    )
    assert (files.transport, files.command, files.args) == ("stdio", "uvx", ["a", "b"])
    assert remote.headers == {"Authorization": "Bearer t"} and remote.enabled
    assert off.transport == "sse" and not off.enabled
    for c in (files, remote, off):
        assert not c.problem and c.auth is None and c.allowed_tools is None


def test_both_forms_read_the_same():
    entry = {"url": "https://x.example/mcp", "timeout": 5, "min_interval_s": {"q": 15}}
    [a] = parse_servers({"s": entry})
    [b] = parse_servers([{"id": "s", **entry}])
    [c] = parse_servers([{"name": "s", **entry}])
    assert a == b == c and a.transport == "streamable_http"


@pytest.mark.parametrize(
    "entry, transport",
    [
        ({"url": "https://x/mcp"}, "streamable_http"),
        ({"type": "http", "url": "https://x/mcp"}, "streamable_http"),
        ({"type": "sse", "url": "https://x/sse"}, "sse"),
        ({"command": "x"}, "stdio"),
    ],
)
def test_transport_is_what_the_entry_says_or_needs(entry, transport):
    config = parse_server("s", entry)
    assert config.transport == transport and not config.problem


@pytest.mark.parametrize(
    "entry, words",
    [
        ("x", "not an object"),
        ({}, "needs command"),
        ({"transport": "sse"}, "needs url"),
        ({"transport": "carrier-pigeon", "url": "u"}, "transport must be"),
        ({"url": "u", "headers": ["SECRET"]}, "headers must be"),
        ({"url": "u", "auth": {"type": "SECRET"}}, "auth must be"),
        ({"url": "u", "timeout": 0}, "timeout must be"),
        ({"url": "u", "allowed_tools": "SECRET"}, "allowed_tools must be"),
        ({"url": "u", "min_interval_s": {"a": "SECRET"}}, "min_interval_s must be"),
    ],
)
def test_a_mistake_is_named_without_its_value(entry, words):
    problem = parse_server("s", entry).problem
    assert words in problem and "SECRET" not in problem


def test_an_unknown_setting_is_said_and_ignored(caplog):
    config = parse_server("s", {"url": "https://x/mcp", "alowed_tools": ["SECRET"]})
    assert not config.problem
    assert "alowed_tools" in caplog.text and "SECRET" not in caplog.text


# ── connecting ──


@pytest.mark.asyncio
async def test_one_bad_server_harms_no_other_and_all_are_seen(serve, pool):
    good = serve(plain_server())
    shut = serve(lambda m, h, msg: Answer(status=401))
    m = pool(
        {
            "good": {"url": good.url},
            "shut": {"url": shut.url},
            "gone": {"url": "http://127.0.0.1:9/mcp?key=SECRET"},
            "wrong": {"url": 5},
            "off": {"url": good.url, "enabled": False},
        }
    )
    try:
        await until(
            lambda: (
                "connecting"
                not in [s["state"] for s in m.get_stats()["servers"].values()]
            )
        )
        stats = m.get_stats()
        assert {k: v["state"] for k, v in stats["servers"].items()} == {
            "good": "connected",
            "shut": "auth_required",
            "gone": "failed",
            "wrong": "invalid",
            "off": "disabled",
        }
        assert (stats["connected_servers"], stats["total_tools"]) == (1, 1)
        assert stats["servers"]["gone"]["reason"] and "SECRET" not in json.dumps(stats)
    finally:
        await m.disconnect_all()


@pytest.mark.asyncio
async def test_the_engine_does_not_wait_for_a_silent_server(
    serve, tmp_path, monkeypatch
):
    import threading

    let_go = threading.Event()

    def silent(method, headers, msg):
        let_go.wait(5)

    path = tmp_path / "mcp.json"
    path.write_text(json.dumps({"mcpServers": {"s": {"url": serve(silent).url}}}))
    monkeypatch.setattr(mcp_client, "_instance", None)
    m = await asyncio.wait_for(init_mcp_client(str(path)), 1)
    assert state(m, "s") == "connecting"
    await asyncio.wait_for(m.disconnect_all(), 2)
    let_go.set()


@pytest.mark.asyncio
async def test_a_server_that_comes_later_is_found(serve, pool, monkeypatch):
    monkeypatch.setattr(mcp_client, "_RETRY_S", 0.05)
    up = []
    base = plain_server()
    s = serve(lambda m, h, msg: base(m, h, msg) if up else Answer(status=503))
    m = pool({"s": {"url": s.url}})
    try:
        await until(lambda: state(m, "s") == "failed")
        up.append(1)
        await until(lambda: state(m, "s") == "connected")
        assert m.get_stats()["total_tools"] == 1
    finally:
        await m.disconnect_all()


@pytest.mark.asyncio
async def test_a_request_does_not_wait_for_the_next_attempt(serve, pool, monkeypatch):
    monkeypatch.setattr(mcp_client, "_RETRY_S", 600.0)
    up = []
    base = plain_server()
    s = serve(lambda m, h, msg: base(m, h, msg) if up else Answer(status=503))
    m = pool({"s": {"url": s.url}})
    try:
        await until(lambda: state(m, "s") == "failed")
        with pytest.raises(MCPCallError, match="503"):
            await m.server("s").list_tools()
        up.append(1)
        assert [t.name for t in await m.server("s").list_tools()] == ["echo"]
        assert state(m, "s") == "connected"
    finally:
        await m.disconnect_all()


# ── borrowing ──


@pytest.mark.asyncio
async def test_two_servers_with_one_tool_name_are_both_usable(serve, pool):
    def named(name):
        base = plain_server()

        def answer(method, headers, msg):
            if method == "tools/call":
                return ok(msg, {"content": [{"type": "text", "text": name}]})
            return base(method, headers, msg)

        return serve(answer).url

    m = pool({"a": {"url": named("A")}, "b": {"url": named("B")}})
    try:
        for name, said in (("a", "A"), ("b", "B")):
            server = m.server(name)
            await server.list_tools()
            assert (await server.call_tool("echo", {})).text == said
        names = [t["function"]["name"] for t in m.get_tools_as_openai()]
        assert names == ["a__echo", "b__echo"]
        with pytest.raises(KeyError, match="a, b"):
            await m.call_tool("echo", {})
        assert (await m.call_tool("echo", {}, "b"))["content"][0]["text"] == "B"
        assert m.server("c") is None
    finally:
        await m.disconnect_all()


@pytest.mark.asyncio
async def test_the_operators_list_limits_what_is_seen_and_what_is_run(serve, pool):
    s = serve(plain_server(tools=("read", "pay")))
    m = pool({"s": {"url": s.url, "allowed_tools": ["read"]}})
    try:
        server = m.server("s")
        assert [t.name for t in await server.list_tools()] == ["read"]
        with pytest.raises(McpError, match="does not allow"):
            await server.call_tool("pay", {})
        assert not s.of("tools/call")
    finally:
        await m.disconnect_all()


@pytest.mark.asyncio
async def test_a_changed_tool_list_is_read_again(serve, pool):
    tools = ["old"]

    def answer(method, headers, msg):
        if method == "tools/call":
            change = {"jsonrpc": "2.0", "method": "notifications/tools/list_changed"}
            reply = {"jsonrpc": "2.0", "id": msg["id"], "result": {"content": []}}
            return Answer(
                sse="".join(f"data: {json.dumps(x)}\n\n" for x in (change, reply))
            )
        return plain_server(tools=tools)(method, headers, msg)

    s = serve(answer)
    m = pool({"s": {"url": s.url}})
    try:
        server = m.server("s")
        assert [t.name for t in await server.list_tools()] == ["old"]
        tools[:] = ["new"]
        assert [t.name for t in await server.list_tools()] == ["old"]  # nobody said so
        await server.call_tool("old", {})
        assert [t.name for t in await server.list_tools()] == ["new"]
    finally:
        await m.disconnect_all()


@pytest.mark.asyncio
async def test_a_request_closes_its_own_connections_and_not_the_borrowed(serve, pool):
    from yunshu_gateway.server_tools.runtime import ServerToolRuntime

    s = serve(plain_server())
    m = pool({"s": {"url": s.url}})
    try:
        rt = ServerToolRuntime([])
        server = rt.mcp_borrow("s", m.server("s"))
        await server.list_tools()
        await rt.aclose()
        assert state(m, "s") == "connected" and "DELETE" not in s.methods()
        assert (await m.server("s").call_tool("echo", {})).text == "echo"
        assert len(s.of("initialize")) == 1
    finally:
        await m.disconnect_all()
    assert "DELETE" in s.methods()


# ── stdio ──

STDIO = r"""
import json, os, sys
modern = "modern" in sys.argv
def say(m): print(json.dumps({"jsonrpc": "2.0", **m}), flush=True)
for line in sys.stdin:
    msg = json.loads(line)
    if "id" not in msg or "method" not in msg: continue
    rid, method = msg["id"], msg["method"]
    if modern and method == "initialize":
        say({"id": rid, "error": {"code": -32601, "message": "use 2026-07-28"}}); continue
    if modern and "_meta" not in msg["params"]:
        say({"id": rid, "error": {"code": -32602, "message": "no _meta"}}); continue
    if method == "server/discover": say({"id": rid, "result": {"supportedVersions": ["2026-07-28"]}})
    elif method == "tools/list":
        if not msg["params"].get("cursor"):
            say({"id": rid, "result": {"tools": [{"name": "one"}], "nextCursor": "2"}})
        else: say({"id": rid, "result": {"tools": [{"name": "two"}]}})
    elif method == "tools/call":
        say({"id": rid, "method": "ping"})  # the server's own request, with an id we also use
        pong = json.loads(sys.stdin.readline())
        text = os.environ.get("GREETING", "") + json.dumps(pong.get("result"))
        say({"id": rid, "result": {"content": [{"type": "text", "text": text}]}})
    else: say({"id": rid, "result": {"protocolVersion": "2025-06-18"}})
"""


@pytest.mark.parametrize("era", ["session", "modern"])
@pytest.mark.asyncio
async def test_a_program_on_this_machine_in_both_eras(tmp_path, pool, era):
    script = tmp_path / "server.py"
    script.write_text(STDIO)
    m = pool(
        {
            "s": {
                "command": sys.executable,
                "args": [str(script), era],
                "env": {"GREETING": "hi "},
            }
        }
    )
    try:
        server = m.server("s")
        assert [t.name for t in await server.list_tools()] == ["one", "two"]
        assert (await server.call_tool("one", {})).text == "hi {}"
    finally:
        await m.disconnect_all()


@pytest.mark.asyncio
async def test_running_pool_notices_cli_add_change_and_remove_without_restart(
    serve, tmp_path, monkeypatch
):
    from typer.testing import CliRunner

    from yunshu_cli import app

    monkeypatch.setattr(mcp_client, "_SIGN_IN_LOOK_S", 0.02)
    monkeypatch.delenv("YUNSHU_MCP_SERVERS", raising=False)
    path = tmp_path / "mcp.json"
    s, other = (
        serve(plain_server(tools=("first",))),
        serve(plain_server(tools=("second",))),
    )
    m = MCPClientManager()
    m.start(str(path))  # no file and no servers when the engine starts
    try:
        added = await asyncio.to_thread(
            CliRunner().invoke, app, ["mcp", "add", "s", s.url, "--config", str(path)]
        )
        assert added.exit_code == 0, added.output
        await until(lambda: m.server("s") is not None)
        assert [t.name for t in await m.server("s").list_tools()] == ["first"]
        retired = m.server("s")
        path.write_text(json.dumps({"mcpServers": {"s": {"url": other.url}}}))
        await until(lambda: m.server("s").config.url == other.url)
        assert [t.name for t in await m.server("s").list_tools()] == ["second"]
        with pytest.raises(MCPCallError):
            await retired.list_tools()
        removed = await asyncio.to_thread(
            CliRunner().invoke, app, ["mcp", "remove", "s", "--config", str(path)]
        )
        assert removed.exit_code == 0, removed.output
        await until(lambda: m.server("s") is None)
        assert not m.list_tools()
    finally:
        await m.disconnect_all()


@pytest.mark.asyncio
async def test_shared_editor_preserves_array_files_and_serializes_changes(tmp_path):
    from yunshu_engine.mcp_config import ConfigError, write_server

    path = tmp_path / "mcp.json"
    before = {
        "note": "keep",
        "servers": [{"name": "old", "url": "https://old.example/mcp"}],
    }
    path.write_text(json.dumps(before))
    await asyncio.gather(
        *(
            write_server(f"s{i}", {"url": f"https://s{i}.example/mcp"}, path=path)
            for i in range(12)
        )
    )
    data = json.loads(path.read_text())
    assert data["note"] == "keep" and len(data["servers"]) == 13
    await write_server(
        "old", {"url": "https://changed.example/mcp"}, path=path, replace=True
    )
    await write_server("old", None, path=path)
    assert len(json.loads(path.read_text())["servers"]) == 12
    with pytest.raises(ConfigError):
        await write_server(
            "stdio", {"command": "does-not-run"}, path=path, allow_stdio=False
        )
    assert path.stat().st_mode & 0o777 == 0o600


@pytest.mark.asyncio
async def test_an_empty_file_overrides_env_and_a_broken_reload_keeps_the_last_valid_servers(
    serve, tmp_path, monkeypatch
):
    monkeypatch.setenv("YUNSHU_MCP_SERVERS", '[{"id":"env","command":"does-not-run"}]')
    monkeypatch.setattr(mcp_client, "_SIGN_IN_LOOK_S", 0.02)
    s = serve(plain_server())
    path = tmp_path / "mcp.json"
    path.write_text(json.dumps({"mcpServers": {"s": {"url": s.url}}}))
    m = MCPClientManager()
    m.start(str(path))
    try:
        handle = m.server("s")
        await handle.list_tools()
        path.write_text("{broken")
        await asyncio.sleep(0.06)
        assert m.server("s").config == handle.config
        assert [t.name for t in await handle.list_tools()] == ["echo"]
        path.write_text('{"mcpServers":{}}')
        await until(lambda: not m.get_stats()["servers"])
    finally:
        await m.disconnect_all()
