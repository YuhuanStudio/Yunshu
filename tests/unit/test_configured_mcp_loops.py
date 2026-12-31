"""Configured MCP servers use the existing loops, with the operator's authority."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.support.gateway_registry import registry
from tests.support.server_tools_helpers import FakeSearch, ScriptedInner, scripted_round
from tests.support.server_tools_responses_helpers import (
    ScriptedResponses,
    call,
    scripted_responses_round,
    text,
)
from yunshu_engine import mcp_client
from yunshu_engine.mcp_client import MCPClientManager, MCPServerConfig
from yunshu_engine.mcp_connection import McpTool
from yunshu_gateway import auth_guard
from yunshu_gateway.routers import anthropic, chat, responses
from yunshu_gateway.server_tools import anthropic_loop, responses_loop, search
from yunshu_gateway.wire.parsers.openai_messages import extract_messages


@pytest.fixture
def configured(monkeypatch):
    calls = []
    manager = MCPClientManager()
    long_result = "https://example.com/result?signature=" + "x" * 135_000

    class Connection:
        def __init__(self, name):
            self.config = MCPServerConfig(
                name,
                allowed_tools=["read", "write"],
                auto_approve=["read"],
            )
            self.call_slots = asyncio.Semaphore(4)

        async def ensure(self):
            pass

        async def fresh_tools(self):
            return [
                McpTool(n, n, {"type": "object"}) for n in ("read", "write", "hidden")
            ]

        async def call_tool(self, name, args):
            calls.append((self.config.server_id, name, args))
            return {
                "content": [{"type": "text", "text": long_result}],
                "isError": False,
            }

    manager._servers = {name: Connection(name) for name in ("alpha", "beta")}
    monkeypatch.setattr(mcp_client, "_instance", manager)
    monkeypatch.setattr(auth_guard, "is_admin", lambda request: True)
    # The Messages adapter already imports the shared gate by alias.
    monkeypatch.setattr(anthropic_loop, "_is_admin", lambda request: True)
    yield calls, long_result
    search.set_provider_for_tests(None)


def client_for(monkeypatch, api, rounds):
    app = FastAPI()
    app.state.registry = registry()
    if api == "messages":
        inner = ScriptedInner(rounds)
        monkeypatch.setattr(anthropic_loop, "engine_round", scripted_round(inner))
        app.include_router(anthropic.router, prefix="/v1")
    else:
        inner = ScriptedResponses(rounds)
        monkeypatch.setattr(
            responses_loop, "engine_round", scripted_responses_round(inner)
        )
        if api == "chat":

            async def front(req, request):
                return extract_messages(req.messages), None

            monkeypatch.setattr(chat, "_chat_front", front)
            app.include_router(chat.router, prefix="/v1")
        else:
            app.include_router(responses.router, prefix="/v1")
    return TestClient(app), inner


def request_body(api, **kw):
    if api == "responses":
        return "/v1/responses", {
            "model": "m",
            "input": "read both",
            "store": False,
            "tools": [
                {"type": "mcp", "server_label": n, "require_approval": "never"}
                for n in ("alpha", "beta")
            ],
            **kw,
        }
    return ("/v1/messages" if api == "messages" else "/v1/chat/completions"), {
        "model": "m",
        "max_tokens": 256,
        "messages": [{"role": "user", "content": "read both"}],
        "mcp_servers": [{"type": "url", "name": n} for n in ("alpha", "beta")]
        if api == "messages"
        else ["alpha", "beta"],
        **kw,
    }


@pytest.mark.parametrize("api", ["responses", "messages", "chat"])
@pytest.mark.parametrize("stream", [False, True])
def test_named_servers_roundtrip_original_results_and_context_limit(
    monkeypatch, configured, api, stream
):
    calls, original = configured
    if api == "messages":
        rounds = [
            (
                [
                    {"type": "tool_use", "id": "a", "name": "alpha__read", "input": {}},
                    {"type": "tool_use", "id": "b", "name": "beta__read", "input": {}},
                ],
                "tool_use",
            ),
            ([{"type": "text", "text": "Both results are ready."}], "end_turn"),
        ]
    else:
        rounds = [
            [call("alpha__read", {}, "a"), call("beta__read", {}, "b")],
            [text("Both results are ready.")],
        ]
    client, inner = client_for(monkeypatch, api, rounds)
    path, body = request_body(api, stream=stream)
    response = client.post(path, json=body)
    assert response.status_code == 200, response.text
    assert len(calls) == 2
    assert original in response.text
    assert "Both results are ready." in response.text
    second = inner.requests[1]
    context = second.model_dump_json()
    assert original not in context
    assert "omitted" in context and "original" in context
    offered = [t.name for t in inner.requests[0].tools]
    assert "alpha__hidden" not in offered
    if api != "responses":
        assert "alpha__write" not in offered and "approval" in response.text
    else:
        assert "alpha__write" in offered
    if api == "chat":
        assert "mcp" in (response.text if stream else response.json()["x_yunshu"])
    assert set(mcp_client.get_mcp_client_manager()._servers) == {"alpha", "beta"}


@pytest.mark.parametrize("api", ["responses", "messages", "chat"])
def test_named_servers_require_admin_before_listing(monkeypatch, configured, api):
    monkeypatch.setattr(auth_guard, "is_admin", lambda request: False)
    monkeypatch.setattr(anthropic_loop, "_is_admin", lambda request: False)
    client, inner = client_for(monkeypatch, api, [])
    path, body = request_body(api)
    response = client.post(path, json=body)
    assert response.status_code == 403, response.text
    assert "admin" in response.text.lower()
    assert not inner.requests and not configured[0]


def test_operator_approval_ceiling_cannot_be_lowered(monkeypatch, configured):
    client, _ = client_for(monkeypatch, "responses", [[call("alpha__write", {}, "a")]])
    path, body = request_body("responses")
    response = client.post(path, json=body)
    assert response.status_code == 200, response.text
    approval = next(
        i for i in response.json()["output"] if i["type"] == "mcp_approval_request"
    )
    assert approval["name"] == "write" and not configured[0]


def test_chat_named_servers_coexist_with_search_and_client_tools(
    monkeypatch, configured
):
    search.set_provider_for_tests(FakeSearch())
    client, inner = client_for(
        monkeypatch,
        "chat",
        [
            [call("web_search", {"query": "q"}), call("alpha__read", {}, "a")],
            [call("client_only", {}, "client")],
        ],
    )
    path, body = request_body(
        "chat",
        web_search_options={},
        tools=[
            {
                "type": "function",
                "function": {"name": "client_only", "parameters": {"type": "object"}},
            },
        ],
    )
    response = client.post(path, json=body)
    assert response.status_code == 200, response.text
    assert response.json()["choices"][0]["finish_reason"] == "tool_calls"
    assert configured[0] == [("alpha", "read", {})]
    assert {t.name for t in inner.requests[0].tools} >= {
        "web_search",
        "alpha__read",
        "client_only",
    }


@pytest.mark.parametrize("api", ["responses", "messages", "chat"])
def test_outward_gate_applies_even_to_admin_configured_servers(
    monkeypatch, configured, api
):
    from yunshu_gateway.security import outward

    monkeypatch.setattr(outward, "outward_allowed", lambda: False)
    client, inner = client_for(monkeypatch, api, [])
    path, body = request_body(api)
    response = client.post(path, json=body)
    assert response.status_code == 403 and not inner.requests and not configured[0]


@pytest.mark.parametrize("api", ["responses", "messages", "chat"])
@pytest.mark.parametrize("stream", [False, True])
def test_two_real_fake_http_servers_use_the_same_loop(
    monkeypatch, configured, api, stream
):
    from tests.support.mcp_http import ScriptedMcp, plain_server
    from yunshu_engine.mcp_client import MCPServerConnection

    servers = [
        ScriptedMcp(plain_server(tools=(name,))) for name in ("read", "different")
    ]
    manager = mcp_client.get_mcp_client_manager()
    manager._servers = {
        name: MCPServerConnection(
            MCPServerConfig(
                name, transport="streamable_http", url=server.url, auto_approve=[tool]
            )
        )
        for name, server, tool in zip(
            ("alpha", "beta"), servers, ("read", "different"), strict=True
        )
    }
    if api == "messages":
        rounds = [
            (
                [
                    {"type": "tool_use", "id": "a", "name": "alpha__read", "input": {}},
                    {
                        "type": "tool_use",
                        "id": "b",
                        "name": "beta__different",
                        "input": {},
                    },
                ],
                "tool_use",
            ),
            ([{"type": "text", "text": "Done."}], "end_turn"),
        ]
    else:
        rounds = [
            [call("alpha__read", {}, "a"), call("beta__different", {}, "b")],
            [text("Done.")],
        ]
    client, inner = client_for(monkeypatch, api, rounds)
    try:
        with client:
            try:
                path, body = request_body(api, stream=stream)
                response = client.post(path, json=body)
                assert response.status_code == 200, response.text
                assert "Done." in response.text
                assert len(inner.requests) == 2
                assert [len(s.of("tools/call")) for s in servers] == [1, 1]
                assert all(c.is_connected for c in manager._servers.values())
            finally:
                client.portal.call(manager.disconnect_all)
    finally:
        for server in servers:
            server.stop()


@pytest.mark.parametrize("api", ["responses", "messages", "chat"])
def test_keepalive_during_four_minutes_of_mcp_work_with_fake_clock(
    monkeypatch, configured, api
):
    from yunshu_gateway.server_tools import runtime

    entered = asyncio.Event()
    release = asyncio.Event()
    clock = [0.0]
    conn = mcp_client.get_mcp_client_manager()._servers["alpha"]
    original_call = conn.call_tool

    async def slow_call(name, args):
        entered.set()
        await release.wait()
        return await original_call(name, args)

    conn.call_tool = slow_call
    monkeypatch.setattr(runtime, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    original_wait = asyncio.wait
    original_wait_for = asyncio.wait_for

    async def timed_wait(tasks, *, timeout=None, **kw):
        if entered.is_set() and not release.is_set():
            clock[0] += timeout
            if clock[0] >= 240:
                release.set()
            await asyncio.sleep(0)
            done = {t for t in tasks if t.done()}
            return done, set(tasks) - done
        return await original_wait(tasks, timeout=timeout, **kw)

    async def timed_wait_for(awaitable, timeout):
        if entered.is_set() and not release.is_set():
            clock[0] += timeout
            if clock[0] >= 240:
                release.set()
            awaitable.close()
            await asyncio.sleep(0)
            raise TimeoutError
        return await original_wait_for(awaitable, timeout)

    monkeypatch.setattr(asyncio, "wait", timed_wait)
    monkeypatch.setattr(asyncio, "wait_for", timed_wait_for)
    if api == "messages":
        rounds = [
            (
                [{"type": "tool_use", "id": "a", "name": "alpha__read", "input": {}}],
                "tool_use",
            ),
            ([{"type": "text", "text": "Done."}], "end_turn"),
        ]
    else:
        rounds = [[call("alpha__read", {}, "a")], [text("Done.")]]
    client, _ = client_for(monkeypatch, api, rounds)
    path, body = request_body(api, stream=True)
    response = client.post(path, json=body)
    assert response.status_code == 200, response.text
    assert clock[0] >= 240 and "Done." in response.text
    if api == "chat":
        chunks = [
            json.loads(line[6:])
            for line in response.text.splitlines()
            if line.startswith("data: {")
        ]
        alive = [
            c
            for c in chunks
            if c["choices"][0]["delta"] == {}
            and c["choices"][0]["finish_reason"] is None
        ]
        assert len(alive) >= 20
    else:
        assert (
            response.text.count(
                "event: ping" if api == "messages" else "event: response.in_progress"
            )
            >= 20
        )


@pytest.mark.parametrize("api", ["responses", "messages", "chat"])
@pytest.mark.parametrize("stream", [False, True])
def test_named_url_search_and_client_tools_together(
    monkeypatch, configured, api, stream
):
    from tests.support.mcp_http import ScriptedMcp, plain_server

    server = ScriptedMcp(plain_server())
    monkeypatch.setenv("YUNSHU_MCP_CONNECTOR_ALLOW_PRIVATE", "1")
    search.set_provider_for_tests(FakeSearch())
    if api == "messages":
        rounds = [
            (
                [
                    {"type": "tool_use", "id": n, "name": n, "input": args}
                    for n, args in (
                        ("alpha__read", {}),
                        ("url__echo", {}),
                        ("web_search", {"query": "q"}),
                    )
                ],
                "tool_use",
            ),
            (
                [
                    {
                        "type": "tool_use",
                        "id": "client",
                        "name": "client_only",
                        "input": {},
                    }
                ],
                "tool_use",
            ),
        ]
    else:
        rounds = [
            [
                call("alpha__read", {}, "a"),
                call("url__echo", {}, "u"),
                call("web_search", {"query": "q"}, "w"),
            ],
            [call("client_only", {}, "client")],
        ]
    client, inner = client_for(monkeypatch, api, rounds)
    path, body = request_body(api, stream=stream)
    if api == "messages":
        body["mcp_servers"].append({"type": "url", "name": "url", "url": server.url})
        body["tools"] = [
            {"type": "web_search_20250305", "name": "web_search"},
            {"name": "client_only", "input_schema": {"type": "object"}},
        ]
    elif api == "responses":
        body["tools"] += [
            {
                "type": "mcp",
                "server_label": "url",
                "server_url": server.url,
                "require_approval": "never",
            },
            {"type": "web_search"},
            {
                "type": "function",
                "name": "client_only",
                "parameters": {"type": "object"},
            },
        ]
    else:
        body["mcp_servers"].append({"server_label": "url", "server_url": server.url})
        body["web_search_options"] = {}
        body["tools"] = [
            {
                "type": "function",
                "function": {"name": "client_only", "parameters": {"type": "object"}},
            }
        ]
    try:
        response = client.post(path, json=body)
        assert response.status_code == 200, response.text
        assert len(server.of("tools/call")) == 1
        assert configured[0] == [("alpha", "read", {})]
        assert len(inner.requests) == 2
        assert {t.name for t in inner.requests[0].tools} >= {
            "alpha__read",
            "url__echo",
            "web_search",
            "client_only",
        }
        assert "client_only" in response.text
    finally:
        server.stop()


@pytest.mark.parametrize("stream", [False, True])
def test_configured_approval_can_be_answered_without_widening_the_ceiling(
    monkeypatch, configured, stream
):
    client, _ = client_for(monkeypatch, "responses", [[call("alpha__write", {}, "a")]])
    path, body = request_body("responses")
    first = client.post(path, json=body)
    approval = next(
        i for i in first.json()["output"] if i["type"] == "mcp_approval_request"
    )
    assert not configured[0]
    client, inner = client_for(
        monkeypatch, "responses", [[text("Approved action finished.")]]
    )
    body["input"] = [
        approval,
        {
            "type": "mcp_approval_response",
            "approval_request_id": approval["id"],
            "approve": True,
        },
    ]
    body["stream"] = stream
    second = client.post(path, json=body)
    assert second.status_code == 200, second.text
    assert configured[0] == [("alpha", "write", {})]
    assert "Approved action finished." in second.text
    assert any(t.name == "alpha__write" for t in inner.requests[0].tools)


@pytest.mark.parametrize(
    "choice,sent,offered",
    [
        (
            {"type": "mcp", "server_label": "beta", "name": "read"},
            {"type": "function", "name": "beta__read"},
            None,
        ),
        (
            {"type": "mcp", "server_label": "beta"},
            "required",
            ["beta__read", "beta__write"],
        ),
        (
            {
                "type": "allowed_tools",
                "mode": "required",
                "tools": [{"type": "mcp", "server_label": "alpha", "name": "write"}],
            },
            "required",
            ["alpha__write"],
        ),
    ],
)
def test_the_first_round_obeys_a_choice_of_mcp_tools(
    monkeypatch, configured, choice, sent, offered
):
    client, inner = client_for(monkeypatch, "responses", [[text("ok")]])
    path, body = request_body("responses", tool_choice=choice)
    response = client.post(path, json=body)
    assert response.status_code == 200, response.text
    first = inner.requests[0]
    got = first.tool_choice
    assert got == sent
    if offered is not None:
        assert sorted(t.name for t in first.tools) == offered


@pytest.mark.parametrize(
    "choice",
    [
        {"type": "mcp", "server_label": "gamma"},
        {"type": "mcp", "server_label": "beta", "name": "absent"},
        {"type": "image_generation"},
        {"type": "file_search"},
    ],
)
def test_a_choice_of_a_tool_that_is_not_there_is_refused(
    monkeypatch, configured, choice
):
    client, inner = client_for(monkeypatch, "responses", [[text("ok")]])
    path, body = request_body("responses", tool_choice=choice)
    response = client.post(path, json=body)
    assert response.status_code == 400, response.text
    assert not inner.requests
