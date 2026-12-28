"""A tool the client declared is the client's: the server never runs it. It runs an MCP tool only when
the request names the MCP server (Responses ``{"type": "mcp"}``, Messages ``mcp_servers``), the same
streaming and not, and never with arguments it could not parse."""

from __future__ import annotations

import json

import pytest

from yunshu_engine import tool_format as tf
from yunshu_engine.mcp_connection import McpCallResult, McpTool
from yunshu_gateway.server_tools import runtime

from .faults.conftest import make_app  # noqa: F401
from .faults.harness import FakeEngine, Script, asgi_call, running_app


class _Manager:
    """The server-configured MCP pool: everything it is asked to run is recorded."""

    def __init__(self):
        self.calls: list = []

    async def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        return "ran"


class _Connection:
    def __init__(self, calls):
        self.calls = calls

    async def list_tools(self):
        return [McpTool("read_file", "read", {"type": "object", "properties": {}})]

    async def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        return McpCallResult(
            text="ran",
            is_error=False,
            content=[],
            raw={"content": [{"type": "text", "text": "ran"}]},
        )

    async def close(self):
        pass


class _Rounds(FakeEngine):
    """First round writes ``call``, later rounds answer."""

    def __init__(self, call: str):
        super().__init__(model="m")
        self._yunshu_tool_formats = (tf.HERMES,)
        self.call = call
        self.n = 0

    async def _run_inner(self, kwargs):
        sent = kwargs.get("messages") or kwargs.get("prompt")
        asked = "go" in str(sent)  # not a warm-up generation
        self.script = Script.ok(self.call if asked and self.n == 0 else "done")
        self.n += asked
        async for out in super()._run_inner(kwargs):
            yield out


def _call(name, arguments='{"path": "/x"}'):
    return f'<tool_call>{{"name": "{name}", "arguments": {arguments}}}</tool_call>'


@pytest.fixture
def mcp(monkeypatch):
    calls: list = []

    async def connect(self, key, url, *, headers=None, authorization=None):
        conn = self._mcp.get(key) or _Connection(calls)
        self._mcp[key] = conn
        return conn

    monkeypatch.setattr(runtime.ServerToolRuntime, "mcp_connect", connect)
    return calls


CLIENT_TOOL = {"name": "read_file", "parameters": {"type": "object"}}


def _chat(stream):
    return "/v1/chat/completions", {
        "model": "m",
        "messages": [{"role": "user", "content": "go"}],
        "stream": stream,
        "tools": [{"type": "function", "function": CLIENT_TOOL}],
    }


def _responses(stream, *, mcp_tool=True, extra=()):
    tools = [{"type": "function", **t} for t in extra]
    if mcp_tool:
        tools.append(
            {
                "type": "mcp",
                "server_label": "srv",
                "server_url": "https://mcp.example.com/mcp",
                "require_approval": "never",
            }
        )
    return "/v1/responses", {
        "model": "m",
        "input": "go",
        "stream": stream,
        "tools": tools,
    }


def _messages(stream, *, extra=()):
    return "/v1/messages", {
        "model": "m",
        "max_tokens": 64,
        "messages": [{"role": "user", "content": "go"}],
        "stream": stream,
        "mcp_servers": [
            {"type": "url", "name": "srv", "url": "https://mcp.example.com/mcp"}
        ],
        "tools": [{"name": t["name"], "input_schema": t["parameters"]} for t in extra],
    }


async def _post(make_app, engine, request, manager=None, headers=None):  # noqa: F811
    app = make_app(engine)
    path, body = request
    async with running_app(app):
        app.state.mcp_client = manager or _Manager()
        r = await asgi_call(app, "POST", path, body, headers=headers)
    return r


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("name", ["read_file", "nothing_on_the_server"])
async def test_chat_never_runs_a_clients_tool(make_app, stream, name):  # noqa: F811
    manager = _Manager()
    path, body = _chat(stream)
    body["tools"][0]["function"] = {**CLIENT_TOOL, "name": name}
    r = await _post(make_app, _Rounds(_call(name)), (path, body), manager)
    assert r.status == 200 and name in r.text, r.text
    assert manager.calls == [] and "mcp_tool_results" not in r.text
    if not stream:
        choice = json.loads(r.text)["choices"][0]
        assert choice["finish_reason"] == "tool_calls"
        assert choice["message"]["tool_calls"][0]["function"]["name"] == name


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("dialect", [_responses, _messages])
async def test_a_hosted_mcp_tool_runs_once_and_is_not_handed_back(
    make_app,
    mcp,
    dialect,
    stream,  # noqa: F811
):
    r = await _post(make_app, _Rounds(_call("srv__read_file")), dialect(stream))
    assert r.status == 200, r.text
    assert mcp == [("read_file", {"path": "/x"})]
    assert '"function_call"' not in r.text and '"type": "tool_use"' not in r.text
    assert '"type":"tool_use"' not in r.text


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("dialect", [_responses, _messages])
async def test_a_clients_function_of_the_same_name_is_the_clients(
    make_app,
    mcp,
    dialect,
    stream,  # noqa: F811
):
    extra = [{"name": "srv__read_file", "parameters": {"type": "object"}}]
    r = await _post(
        make_app, _Rounds(_call("srv__read_file")), dialect(stream, extra=extra)
    )
    assert r.status == 200, r.text
    assert mcp == [] and "srv__read_file" in r.text


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("dialect", [_responses, _messages])
@pytest.mark.parametrize("arguments", ['{"path": "/x', '["a"]'])
async def test_arguments_that_do_not_parse_run_nothing(
    make_app,
    mcp,
    dialect,
    stream,
    arguments,  # noqa: F811
):
    engine = _Rounds(_call("srv__read_file", arguments))
    r = await _post(make_app, engine, dialect(stream))
    assert r.status == 200, r.text
    assert mcp == []


@pytest.mark.parametrize("dialect", [_responses, _messages])
@pytest.mark.parametrize("key", ["unknown", "disabled"])
async def test_a_key_that_may_not_infer_runs_nothing(
    make_app,
    mcp,
    dialect,
    key,
    tmp_path,
    monkeypatch,  # noqa: F811
):
    from yunshu_gateway.security import key_store

    monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("YUNSHU_AUTH_DISABLED", raising=False)
    store = key_store.configure(tmp_path / "keys.json")
    try:
        rec, secret = store.create("k")
        store.update(rec.id, {"enabled": False})
        token = secret if key == "disabled" else "nope"
        r = await _post(
            make_app,
            _Rounds(_call("srv__read_file")),
            dialect(False),
            headers={"Authorization": f"Bearer {token}"},
        )
        assert r.status in (401, 403) and mcp == [], r.text
    finally:
        key_store._store = None


def test_arguments_are_the_object_the_model_wrote_or_nothing():
    assert runtime.mcp_args('{"a": 1}') == {"a": 1} and runtime.mcp_args("") == {}
    for bad in ('{"a": "x', "[1]", "nonsense", '"s"'):
        assert "a" not in runtime.mcp_args(bad) and runtime.mcp_args(bad)
    assert json.dumps(runtime.mcp_args(None)) == "{}"
