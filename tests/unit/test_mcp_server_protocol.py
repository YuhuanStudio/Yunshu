"""Yunshu's own MCP server (``/v1/mcp``) as clients of today use it: version negotiation, sessions bound to the
key, the Origin check, SSE answers with progress, cancellation, and the 2026-07-28 form without a handshake."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI

from yunshu_gateway.routers import mcp

META = "io.modelcontextprotocol/"


class _Engine:
    def __init__(self):
        self.delay = 0.0
        self.cancel_event = None
        self.started = asyncio.Event()

    async def generate(self, prompt, **kwargs):
        self.cancel_event = kwargs.get("cancel_event")
        self.started.set()
        await asyncio.sleep(self.delay)
        return {
            "text": "hello",
            "finish_reason": "stop",
            "prompt_tokens": 3,
            "completion_tokens": 1,
        }


class _Registry:
    model_manager = None

    def __init__(self, engine):
        self.engine = engine

    def get_engine(self):
        return self.engine


@pytest.fixture
def engine(monkeypatch):
    monkeypatch.setattr("yunshu_gateway.auth_guard.check_permission", lambda *a: None)
    monkeypatch.setattr(
        "yunshu_gateway.auth_guard.resolve_owner",
        lambda r: r.headers.get("x-test-key", "owner"),
    )
    monkeypatch.setattr(mcp, "_QUICK_S", 0.05)
    monkeypatch.setattr(mcp, "_PROGRESS_S", 0.05)
    return _Engine()


@pytest.fixture
async def client(engine):
    app = FastAPI()
    app.state.registry = _Registry(engine)
    app.include_router(mcp.router, prefix="/v1")
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as c:
        yield c


def _rpc(method, params=None, id=1):
    body = {"jsonrpc": "2.0", "method": method}
    if id is not None:
        body["id"] = id
    if params is not None:
        body["params"] = params
    return body


async def _initialize(client, version="2025-11-25", **headers):
    return await client.post(
        "/v1/mcp",
        json=_rpc("initialize", {"protocolVersion": version, "capabilities": {}}),
        headers=headers,
    )


def _generate(id=2, **params):
    args = {"messages": [{"role": "user", "content": "hi"}]}
    return _rpc("tools/call", {"name": "generate", "arguments": args, **params}, id=id)


def _events(text):
    return [
        json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: ")
    ]


@pytest.mark.parametrize(
    "asked,answered",
    [
        ("2025-11-25", "2025-11-25"),
        ("2025-06-18", "2025-06-18"),
        ("2025-03-26", "2025-03-26"),
        ("2024-11-05", "2024-11-05"),
        ("2099-01-01", "2025-11-25"),
    ],
)
async def test_the_version_is_negotiated(client, asked, answered):
    r = await _initialize(client, asked)
    assert r.json()["result"]["protocolVersion"] == answered
    assert ("mcp-session-id" in r.headers) == (answered != "2024-11-05")


async def test_a_session_belongs_to_its_key_and_can_be_ended(client):
    sid = (await _initialize(client)).headers["mcp-session-id"]
    mine = {"mcp-session-id": sid}
    r = await client.post("/v1/mcp", json=_rpc("ping"), headers=mine)
    assert r.status_code == 200
    other = {**mine, "x-test-key": "key:other"}
    r = await client.post("/v1/mcp", json=_rpc("ping"), headers=other)
    assert r.status_code == 404
    assert (await client.delete("/v1/mcp", headers=other)).status_code == 404
    assert (await client.delete("/v1/mcp", headers=mine)).status_code == 204
    r = await client.post("/v1/mcp", json=_rpc("ping"), headers=mine)
    assert r.status_code == 404
    assert (await client.delete("/v1/mcp")).status_code == 405
    # clients that never initialize keep working
    assert (await client.post("/v1/mcp", json=_rpc("ping"))).status_code == 200


async def test_a_foreign_origin_is_refused_even_with_a_credential(client):
    headers = {"origin": "https://evil.example", "authorization": "Bearer x"}
    r = await client.post("/v1/mcp", json=_rpc("tools/list"), headers=headers)
    assert r.status_code == 403
    assert (await client.get("/v1/mcp/sse", headers=headers)).status_code == 403
    assert (await client.delete("/v1/mcp", headers=headers)).status_code == 403
    local = {"origin": "http://localhost:5173"}
    r = await client.post("/v1/mcp", json=_rpc("tools/list"), headers=local)
    assert r.status_code == 200


async def test_the_rest_reads_check_the_origin_too(client, monkeypatch):
    """The three read routes under ``/v1/mcp`` answer a foreign page the way the POST does.

    A page that rebinds its own name to this machine reads these without a credential, and what they
    hold is the operator's: the tool list, and which MCP servers are connected.
    """
    monkeypatch.setattr("yunshu_gateway.auth_guard.is_admin", lambda request: True)
    foreign = {"origin": "https://evil.example"}
    for path in ("/v1/mcp/tools", "/v1/mcp/client/status", "/v1/mcp/client/tools"):
        assert (await client.get(path, headers=foreign)).status_code == 403, path
    # each answers it in its own shape: the two client reads are REST and say so in "detail", the
    # discovery route is JSON-RPC and says so in "error"
    assert (
        "detail" in (await client.get("/v1/mcp/client/status", headers=foreign)).json()
    )
    assert "error" in (await client.get("/v1/mcp/tools", headers=foreign)).json()
    # a caller with no Origin (a CLI, the console on another local port) still reads them
    assert (await client.get("/v1/mcp/tools")).status_code == 200
    assert (
        await client.get(
            "/v1/mcp/client/tools", headers={"origin": "http://localhost:5173"}
        )
    ).status_code == 200


async def test_tools_say_what_they_do_and_text_is_also_structured(client):
    tools = (await client.post("/v1/mcp", json=_rpc("tools/list"))).json()["result"]
    for tool in tools["tools"]:
        assert tool["annotations"]["destructiveHint"] is False
        assert tool["annotations"]["openWorldHint"] is False
        assert ("outputSchema" in tool) == (tool["name"] == "generate")
    result = (await client.post("/v1/mcp", json=_generate())).json()["result"]
    assert result["structuredContent"] == {
        "text": "hello",
        "finish_reason": "stop",
        "prompt_tokens": 3,
        "completion_tokens": 1,
    }
    assert result["content"] == [{"type": "text", "text": "hello"}]


async def test_a_long_call_is_answered_as_a_stream_with_progress(client, engine):
    engine.delay = 0.3
    r = await client.post(
        "/v1/mcp",
        json=_generate(_meta={"progressToken": "p1"}),
        headers={"accept": "application/json, text/event-stream"},
    )
    assert r.headers["content-type"].startswith("text/event-stream")
    *progress, last = _events(r.text)
    assert len(progress) >= 2
    values = [m["params"]["progress"] for m in progress]
    assert values == sorted(set(values))
    assert {m["params"]["progressToken"] for m in progress} == {"p1"}
    assert last["id"] == 2 and last["result"]["content"][0]["text"] == "hello"


async def test_a_client_that_takes_no_stream_gets_json(client, engine):
    engine.delay = 0.2
    r = await client.post("/v1/mcp", json=_generate())
    assert r.headers["content-type"].startswith("application/json")
    assert r.json()["result"]["content"][0]["text"] == "hello"


@pytest.mark.parametrize("accept", ["application/json", "text/event-stream"])
async def test_a_cancelled_call_stops_and_gets_no_response(client, engine, accept):
    engine.delay = 30
    sid = (await _initialize(client)).headers["mcp-session-id"]
    mine = {"mcp-session-id": sid, "accept": accept}
    call = asyncio.create_task(
        client.post("/v1/mcp", json=_generate(id=7), headers=mine)
    )
    await asyncio.wait_for(engine.started.wait(), 5)
    cancel = _rpc("notifications/cancelled", {"requestId": 7}, id=None)
    # another key cannot stop it
    await client.post("/v1/mcp", json=cancel, headers={"x-test-key": "key:other"})
    assert not engine.cancel_event.is_set()
    r = await client.post("/v1/mcp", json=cancel, headers={"mcp-session-id": sid})
    assert r.status_code == 202
    answer = await asyncio.wait_for(call, 5)
    assert engine.cancel_event.is_set()
    assert '"result"' not in answer.text


def _stateless(method, params=None, *, version="2026-07-28", id=1, **headers):
    meta = {f"{META}protocolVersion": version, f"{META}clientCapabilities": {}}
    params = {**(params or {}), "_meta": meta}
    sent = {
        "accept": "application/json, text/event-stream",
        "mcp-protocol-version": version,
        "mcp-method": method,
    }
    name = params.get("name") or params.get("uri")
    if name:
        sent["mcp-name"] = name
    return {"json": _rpc(method, params, id=id), "headers": {**sent, **headers}}


async def test_2026_07_28_needs_no_handshake(client):
    r = await client.post("/v1/mcp", **_stateless("server/discover"))
    result = r.json()["result"]
    assert result["resultType"] == "complete"
    assert "2026-07-28" in result["supportedVersions"]
    assert result["_meta"][f"{META}serverInfo"]["name"] == "yunshu"
    assert "mcp-session-id" not in r.headers
    r = await client.post("/v1/mcp", **_stateless("tools/list"))
    result = r.json()["result"]
    assert result["ttlMs"] > 0 and result["cacheScope"] == "private"
    args = {"messages": [{"role": "user", "content": "hi"}]}
    r = await client.post(
        "/v1/mcp",
        **_stateless("tools/call", {"name": "generate", "arguments": args}),
    )
    assert r.json()["result"]["content"][0]["text"] == "hello"


@pytest.mark.parametrize(
    "request_,status,code",
    [
        (_stateless("tools/list", version="2099-01-01"), 400, -32022),
        (_stateless("tools/list", **{"mcp-method": "tools/call"}), 400, -32020),
        (
            _stateless("tools/call", {"name": "generate"}, **{"mcp-name": "other"}),
            400,
            -32020,
        ),
        (_stateless("nope/never"), 404, -32601),
        (_stateless("ping"), 404, -32601),
        (
            {
                "json": _rpc("tools/list"),
                "headers": {"mcp-protocol-version": "2026-07-28"},
            },
            400,
            -32602,
        ),
    ],
)
async def test_2026_07_28_refuses_what_it_must(client, request_, status, code):
    r = await client.post("/v1/mcp", **request_)
    assert (r.status_code, r.json()["error"]["code"]) == (status, code)


_RECORDED = json.loads(
    (Path(__file__).parent.parent / "fixtures/mcp_client_requests.json").read_text()
)


@pytest.mark.parametrize("name", sorted(_RECORDED))
async def test_the_recorded_requests_of_a_real_client_are_served(client, name):
    session = ""
    for sent in _RECORDED[name]["requests"]:
        headers = {
            k: v.replace("$SESSION", session) for k, v in sent["headers"].items()
        }
        content = None if sent["body"] is None else json.dumps(sent["body"])
        headers["content-type"] = "application/json"
        r = await client.request(
            sent["method"], "/v1/mcp", headers=headers, content=content
        )
        assert r.status_code == sent["status"], (sent, r.text)
        session = r.headers.get("mcp-session-id", session)


async def test_a_long_call_of_the_older_transport_answers_on_its_own_stream(
    client, engine
):
    """Its client also accepts event streams; the reply belongs to the session's stream, not to the POST."""
    engine.delay = 0.3
    queue: asyncio.Queue = asyncio.Queue()
    mcp._SSE_SESSIONS["old"] = ("owner", queue)
    try:
        call = {
            "name": "generate",
            "arguments": {"messages": [{"role": "user", "content": "hi"}]},
        }
        r = await client.post(
            "/v1/mcp?session=old",
            json=_rpc("tools/call", call),
            headers={"Accept": "application/json, text/event-stream"},
        )
        assert r.status_code == 202
        assert json.loads(queue.get_nowait())["result"]["isError"] is False
    finally:
        mcp._SSE_SESSIONS.pop("old", None)
