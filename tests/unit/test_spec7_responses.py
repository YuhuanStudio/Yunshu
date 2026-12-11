"""SPEC-7 A1-A3 guards: Responses API forced built-in tool_choice, engine-side stops, chained streams."""

from __future__ import annotations

import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.support.gateway_registry import registry
from tests.support.server_tools_helpers import FakeSearch
from tests.support.server_tools_responses_helpers import (
    ScriptedResponses,
    call,
    parse_sse,
    scripted_responses_round,
    text,
)
from tests.support.wire_harness import Script, install
from yunshu_gateway.routers import responses
from yunshu_gateway.server_tools import responses_loop, search

FORCED = {"type": "web_search"}


@pytest.fixture
def make(monkeypatch):
    search.set_provider_for_tests(None)

    def _make(rounds):
        inner = ScriptedResponses(rounds)
        monkeypatch.setattr(
            responses_loop, "engine_round", scripted_responses_round(inner)
        )
        app = FastAPI()
        app.state.registry = registry()
        app.include_router(responses.router, prefix="/v1")
        return TestClient(app), inner

    yield _make
    search.set_provider_for_tests(None)


def _body(**kw):
    return {
        "model": "m",
        "input": "find yunshu",
        "tools": [{"type": "web_search"}],
        "tool_choice": FORCED,
        "store": False,
        **kw,
    }


def test_a1_forced_builtin_tool_choice_stream_returns_the_tool_call(make):
    search.set_provider_for_tests(FakeSearch())
    c, _ = make([[call("web_search", {"query": "q"})], [text("Found it.")]])
    r = c.post("/v1/responses", json=_body(stream=True))
    evs = parse_sse(r.text)
    added = [d["item"]["type"] for n, d in evs if n == "response.output_item.added"]
    assert added[0] == "web_search_call", added
    assert evs[-1][0] == "response.completed"


def test_a1_forced_builtin_tool_choice_non_stream_returns_the_tool_call(make):
    search.set_provider_for_tests(FakeSearch())
    c, _ = make([[call("web_search", {"query": "q"})], [text("Found it.")]])
    out = c.post("/v1/responses", json=_body()).json()
    assert out["output"][0]["type"] == "web_search_call"


def _events(text_):
    return [
        json.loads(b.split("data: ", 1)[1])
        for b in text_.split("\n\n")
        if b.startswith("event:") and "data: {" in b
    ]


@pytest.mark.parametrize("finish", ["abort", "cancelled"])
@pytest.mark.parametrize("stream", [True, False])
def test_a2_engine_stop_without_client_cancel_is_never_incomplete_or_cancelled(
    monkeypatch, finish, stream
):
    client, _ = install(monkeypatch, Script(pieces=["a", "b"], finish_reason=finish))
    r = client.post(
        "/v1/responses", json={"model": "m", "input": "hi", "stream": stream}
    )
    if stream:
        types = [e["type"] for e in _events(r.text)]
        assert types[-1] == "response.failed"
        assert "response.incomplete" not in types
        assert not any("cancel" in t for t in types)
    else:
        assert r.json()["status"] == "failed"


def test_a3_chained_sse_stream_completes_cleanly(monkeypatch):
    client, _ = install(monkeypatch, Script(pieces=["a"]))
    first = client.post(
        "/v1/responses", json={"model": "m", "input": "hi", "store": True}
    ).json()
    client, _ = install(monkeypatch, Script(pieces=["x", "y"]))
    r = client.post(
        "/v1/responses",
        json={
            "model": "m",
            "input": "again",
            "stream": True,
            "previous_response_id": first["id"],
        },
    )
    assert r.status_code == 200, r.text
    types = [e["type"] for e in _events(r.text)]
    assert types[-1] == "response.completed", types
    assert "error" not in types and "internal_error" not in r.text
