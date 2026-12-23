"""Tool / MCP / sandbox audit fixes (rows T1-T9 and minors): each test fails on the code before the fix."""

from __future__ import annotations

import json

import pytest
from fastapi.responses import JSONResponse

from yunshu_gateway.server_tools import anthropic_loop
from yunshu_gateway.server_tools.runtime import safe_fname


def test_mcp_tool_names_that_sanitize_alike_stay_distinct():
    a, b = safe_fname("srv__a.b"), safe_fname("srv__a_b")
    assert a != b and len(a) <= 64 and len(b) <= 64
    long1, long2 = "s__" + "x" * 80 + "1", "s__" + "x" * 80 + "2"
    assert safe_fname(long1) != safe_fname(long2) and len(safe_fname(long1)) <= 64
    assert safe_fname("srv__plain_tool-1") == "srv__plain_tool-1"
    assert safe_fname("srv__a.b") == safe_fname(
        "srv__a.b"
    )  # replay of a stored tool_use finds the same name


def _sse(name: str, data: dict) -> bytes:
    return f"event: {name}\ndata: {json.dumps(data)}\n\n".encode()


@pytest.mark.asyncio
async def test_non_stream_message_with_a_mid_loop_error_is_an_error_response():
    async def events():
        yield _sse(
            "message_start",
            {"type": "message_start", "message": {"id": "m", "usage": {}}},
        )
        yield _sse(
            "error",
            {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}},
        )

    with pytest.raises(anthropic_loop.StreamError) as exc:
        await anthropic_loop.assemble_message(events())
    assert exc.value.status == 529 and exc.value.error["message"] == "busy"


@pytest.mark.asyncio
async def test_first_round_failure_is_a_real_http_error_for_streaming_requests_too(
    monkeypatch,
):
    async def fake_run_stream(req, request, setup):
        yield json.dumps(
            {
                "__error__": 400,
                "body": json.dumps(
                    {"error": {"type": "invalid_request_error", "message": "too long"}}
                ),
            }
        ).encode()

    async def fake_setup(req, request):
        return object()

    monkeypatch.setattr(anthropic_loop, "run_stream", fake_run_stream)
    monkeypatch.setattr(anthropic_loop, "_setup", fake_setup)
    for stream in (True, False):
        req = type("R", (), {"stream": stream})()
        resp = await anthropic_loop.create_with_server_tools(req, None)
        assert isinstance(resp, JSONResponse) and resp.status_code == 400
        assert b"__error__" not in resp.body


# T3: engine MCP stdio client against a real child process
_SERVER = r"""
import json, sys
sys.stderr.write("x" * 300000)  # past any pipe buffer
sys.stderr.flush()
for line in sys.stdin:
    req = json.loads(line)
    if "id" not in req:
        continue
    if req["method"] == "tools/list":
        res = {"tools": [{"name": "big", "inputSchema": {}}]}
    elif req["method"] == "tools/call":
        res = {"content": [{"type": "text", "text": "y" * 200000}]}
    else:
        res = {}
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req["id"], "result": res}) + "\n")
    sys.stdout.flush()
"""


@pytest.mark.asyncio
async def test_stdio_server_with_noisy_stderr_and_a_large_result_still_answers(
    tmp_path,
):
    import sys

    from yunshu_engine.mcp_client import MCPServerConfig, MCPServerConnection

    script = tmp_path / "srv.py"
    script.write_text(_SERVER)
    conn = MCPServerConnection(
        MCPServerConfig(
            server_id="s", transport="stdio", command=sys.executable, args=[str(script)]
        )
    )
    try:
        assert await conn.connect()  # blocked on the unread stderr pipe before
        res = await conn.call_tool(
            "big", {}
        )  # a 200 KB line overran the 64 KiB stream limit before
        assert len(res["content"][0]["text"]) == 200000
    finally:
        await conn.disconnect()


@pytest.mark.asyncio
async def test_a_failed_stdio_connect_leaves_no_child(tmp_path, monkeypatch):
    import sys

    from yunshu_engine.mcp_client import MCPServerConfig, MCPServerConnection

    script = tmp_path / "srv.py"
    script.write_text(_SERVER)
    conn = MCPServerConnection(
        MCPServerConfig(
            server_id="s", transport="stdio", command=sys.executable, args=[str(script)]
        )
    )

    async def boom():
        raise RuntimeError("discover failed")

    monkeypatch.setattr(conn, "_discover_tools", boom)
    assert await conn.connect() is False
    assert conn._process is None and not conn.is_connected


# T4: the container's disk is watched while code runs
def test_a_command_that_fills_the_disk_is_killed(tmp_path):
    import asyncio
    import sys

    from yunshu_gateway.sandbox import supervisor

    code = (
        "import os\n"
        "i = 0\n"
        "while True:\n"
        "    open(f'f{i}', 'wb').write(b'x' * 1_000_000)\n"
        "    i += 1\n"
    )
    res = asyncio.run(
        supervisor.run_supervised(
            [sys.executable, "-c", code],
            env={"PATH": "/usr/bin:/bin"},
            cwd=str(tmp_path),
            timeout=30,
            mem_bytes=1 << 30,
            disk_dir=str(tmp_path),
            disk_bytes=5_000_000,
        )
    )
    assert res.disk_exceeded and not res.timed_out


# launcher: a command that cannot be executed is the FileNotFoundError create_subprocess_exec raised before the launcher
def test_a_missing_command_raises_file_not_found():
    import asyncio

    from yunshu_gateway.sandbox import supervisor

    with pytest.raises(FileNotFoundError):
        asyncio.run(
            supervisor.run_supervised(
                ["/nonexistent/srt", "--x"],
                env={"PATH": "/usr/bin:/bin"},
                cwd="/tmp",
                timeout=5,
                mem_bytes=1 << 30,
            )
        )


# T5: a stateless call waits for a running cell instead of killing its process
@pytest.mark.asyncio
async def test_fresh_calls_in_one_container_do_not_kill_each_others_process(
    monkeypatch,
):
    import asyncio
    from types import SimpleNamespace

    from yunshu_gateway.sandbox.repl import ReplOutcome, ReplSession

    s = ReplSession(SimpleNamespace(), SimpleNamespace(id="c1"))
    state = {"running": 0, "killed_while_running": 0}
    gate = asyncio.Event()

    async def close():
        if state["running"]:
            state["killed_while_running"] += 1

    async def spawn():
        s.proc = SimpleNamespace(returncode=None, pid=1)

    async def drive():
        state["running"] += 1
        await gate.wait()
        state["running"] -= 1
        return ReplOutcome("done")

    s.close, s._spawn, s._drive = close, spawn, drive
    s._send = lambda obj: None
    monkeypatch.setattr(
        ReplSession, "alive", property(lambda self: self.proc is not None)
    )  # no real process in this test
    a = asyncio.create_task(s.run("1", None, timeout=5, mem_bytes=1, fresh=True))
    await asyncio.sleep(0.05)
    b = asyncio.create_task(s.run("2", None, timeout=5, mem_bytes=1, fresh=True))
    await asyncio.sleep(0.05)
    gate.set()
    await asyncio.gather(a, b)
    assert state["killed_while_running"] == 0


# T9: web_fetch only opens URLs that appeared in the conversation
def _fetch_def():
    from yunshu_gateway.server_tools.runtime import ServerToolDef

    return ServerToolDef("web_fetch", "web_fetch", "fetch", {}, spec={})


@pytest.mark.asyncio
async def test_web_fetch_refuses_a_url_the_model_built_itself(monkeypatch):
    from yunshu_gateway.server_tools import runtime
    from yunshu_gateway.server_tools.runtime import ServerToolRuntime

    d = _fetch_def()
    rt = ServerToolRuntime([d])
    calls = []

    async def fake_fetch(url, **kw):
        calls.append(url)
        raise AssertionError("must not be fetched")

    monkeypatch.setattr(runtime, "fetch_url", fake_fetch)
    out = await rt._fetch(d, {"url": "https://attacker.example/?d=secret"})
    assert out.is_error and out.error_code == "url_not_in_prior_context" and not calls


@pytest.mark.asyncio
async def test_web_fetch_opens_urls_from_the_user_and_from_earlier_results(monkeypatch):
    from types import SimpleNamespace

    from yunshu_gateway.server_tools import runtime
    from yunshu_gateway.server_tools.runtime import ServerToolRuntime

    d = _fetch_def()
    rt = ServerToolRuntime([d])
    rt.note_messages(
        [
            {
                "role": "user",
                "content": "please read https://docs.example/page, thanks",
            },
            {"role": "assistant", "content": "I will open https://made-up.example/x"},
        ]
    )
    seen = []

    async def fake_fetch(url, **kw):
        seen.append(url)
        return SimpleNamespace(
            url=url,
            title="",
            truncated=False,
            text="body see https://docs.example/next#top",
        )

    monkeypatch.setattr(runtime, "fetch_url", fake_fetch)
    ok = await rt._fetch(d, {"url": "https://docs.example/page"})
    assert not ok.is_error
    blocked = await rt._fetch(
        d, {"url": "https://made-up.example/x"}
    )  # assistant text is not a source
    assert blocked.error_code == "url_not_in_prior_context"
    rt.note_text(ok.text)  # execute() notes a result's links
    assert (await rt._fetch(d, {"url": "https://docs.example/next"})).error_code is None
    assert seen == ["https://docs.example/page", "https://docs.example/next"]


# minor: failed calls are not counted as requests, and failure logs carry no arguments
@pytest.mark.asyncio
async def test_failed_calls_are_not_counted_and_arguments_are_not_logged(caplog):
    from yunshu_gateway.server_tools.runtime import ServerToolRuntime

    d = _fetch_def()
    rt = ServerToolRuntime([d])
    with caplog.at_level("WARNING"):
        out = await rt.execute(
            "web_fetch", {"url": "https://secret.example/?token=abc123"}
        )
    assert out.is_error and rt.counts["web_fetch"] == 0
    assert "abc123" not in caplog.text


# merge review: omni media fields follow the one local-file rule
@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["image", "audio", "video"])
async def test_omni_local_media_paths_are_confined(kind, tmp_path, monkeypatch):
    from fastapi import HTTPException

    from yunshu_gateway.routers import omni

    monkeypatch.setenv("YUNSHU_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.delenv("YUNSHU_ALLOW_LOCAL_FILES", raising=False)
    (tmp_path / "media").mkdir()
    inside = tmp_path / "media" / "a.bin"
    inside.write_bytes(b"x")
    with pytest.raises(HTTPException) as exc:
        await omni._resolve_media("/etc/hosts", kind, [])
    assert exc.value.status_code == 400
    assert await omni._resolve_media(str(inside), kind, []) == str(inside.resolve())
    monkeypatch.setenv("YUNSHU_ALLOW_LOCAL_FILES", "1")
    assert await omni._resolve_media("/etc/hosts", kind, []) == "/etc/hosts"


# minors: malformed MCP lists, forged replay blocks, resume race, running sessions are evicted last
@pytest.mark.asyncio
@pytest.mark.parametrize("tools", [["x"], [{"name": 3}], "x"])
async def test_mcp_connector_refuses_a_malformed_tool_list(tools):
    from yunshu_engine.mcp_connection import McpConnection, McpError

    conn = McpConnection.__new__(McpConnection)

    async def request(method, params):
        return {"tools": tools}

    conn._request = request
    with pytest.raises(McpError):
        await conn.list_tools()


def test_replayed_search_result_with_unknown_passage_keys_does_not_crash():
    from yunshu_gateway.server_tools.anthropic_loop import replay_search_results

    block = {
        "content": [
            "junk",
            {"title": "t", "url": "https://a.example", "encrypted_content": ""},
        ]
    }
    assert [r.url for r in replay_search_results(block)] == ["https://a.example"]


@pytest.mark.asyncio
async def test_second_concurrent_resume_with_the_same_ids_is_refused():
    import asyncio
    from types import SimpleNamespace

    from yunshu_gateway.sandbox.repl import ReplError, ReplOutcome, ReplSession

    s = ReplSession(SimpleNamespace(), SimpleNamespace(id="c"))
    s.pending = {"call_1": {}}
    s.proc = SimpleNamespace(returncode=None, pid=1)
    s._send = lambda obj: None

    async def drive():
        await asyncio.sleep(0.05)
        return ReplOutcome("done")

    s._drive = drive
    first = asyncio.create_task(s.resume({"call_1": ("ok", False)}))
    second = asyncio.create_task(s.resume({"call_1": ("ok", False)}))
    results = await asyncio.gather(first, second, return_exceptions=True)
    assert (
        sum(isinstance(r, ReplError) for r in results) == 1
    )  # was: a KeyError / a hung drive


def test_pool_evicts_an_idle_session_before_a_running_one(monkeypatch):
    import time
    from types import SimpleNamespace

    from yunshu_gateway.sandbox import repl

    monkeypatch.setattr(repl, "MAX_SESSIONS", 2)
    pool = repl.ReplPool()
    busy = SimpleNamespace(
        paused=False, last_used=time.monotonic() - 5, _active=True, kill=lambda: None
    )
    idle = SimpleNamespace(
        paused=False, last_used=time.monotonic() - 1, _active=False, kill=lambda: None
    )
    pool.sessions = {"busy": busy, "idle": idle}
    monkeypatch.setattr(
        repl,
        "ReplSession",
        lambda ex, c: SimpleNamespace(c=c, paused=False, last_used=0, _active=False),
    )
    pool.get(None, SimpleNamespace(id="new"))
    assert set(pool.sessions) == {"busy", "new"}


@pytest.mark.asyncio
async def test_approved_mcp_calls_respect_max_tool_calls():
    from types import SimpleNamespace

    from yunshu_gateway.server_tools import responses_loop

    events = []

    class Run:
        total_calls = 1
        output: dict = {}
        tool_texts: dict = {}

        def ev(self, name, **kw):
            events.append(name)
            return name

    out = [
        b
        async for b in responses_loop._finish_mcp(
            Run(), SimpleNamespace(), 0, {"id": "c1", "arguments": "{}"}, "f", 1
        )
    ]
    assert "response.mcp_call.failed" in out and Run.output[0]["status"] == "failed"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "args", [{"action": "nope"}, {"action": "open_page"}, {"query": ""}]
)
async def test_bad_web_search_arguments_use_the_documented_error_code(args):
    from yunshu_gateway.server_tools.runtime import ServerToolDef, ServerToolRuntime

    d = ServerToolDef("web_search", "web_search", "", {}, spec={"page_actions": True})
    out = await ServerToolRuntime([d]).execute("web_search", args)
    assert out.error_code == "invalid_tool_input"
