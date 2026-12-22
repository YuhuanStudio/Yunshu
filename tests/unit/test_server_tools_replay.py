"""A turn that sends hosted tool calls back is rebuilt byte for byte as the model read it, so the
prompt cache holds past the first search and the results are still there (scripted rounds)."""

from __future__ import annotations

import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.support.gateway_registry import registry
from tests.support.server_tools_helpers import (
    FakeSearch,
    ScriptedInner,
    scripted_round,
)
from tests.support.server_tools_responses_helpers import (
    ScriptedResponses,
    call,
    parse_sse,
    scripted_responses_round,
    text,
)
from yunshu_gateway.routers import anthropic, responses
from yunshu_gateway.server_tools import (
    anthropic_loop,
    replay_texts,
    responses_loop,
    runtime,
    search,
)
from yunshu_gateway.server_tools.anthropic_loop import normalize_history
from yunshu_gateway.wire.parsers.responses import ResponsesRequest
from yunshu_gateway.wire.parsers.responses_messages import convert_to_messages


@pytest.fixture(autouse=True)
def fresh():
    replay_texts.clear()
    search.set_provider_for_tests(FakeSearch())
    yield
    replay_texts.clear()
    search.set_provider_for_tests(None)


@pytest.fixture
def fake_fetch(monkeypatch):
    class Fetched:
        url = "https://example.com/a"
        title = "A page"
        text = "body text"
        truncated = True
        media_type = "text/plain"
        retrieved_at = "2026-01-01T00:00:00Z"

    async def fetch_url(url, **kw):
        return Fetched()

    monkeypatch.setattr(runtime, "fetch_url", fetch_url)


def _app(router):
    app = FastAPI()
    app.state.registry = registry()
    app.include_router(router, prefix="/v1")
    return TestClient(app)


def _dump(history):
    return json.dumps(
        [m if isinstance(m, dict) else m.model_dump() for m in history],
        sort_keys=True,
    )


def _tool_results(history):
    return [
        (b["content"], b["is_error"])
        for m in history
        if isinstance(m.get("content"), list)
        for b in m["content"]
        if isinstance(b, dict) and b.get("type") == "tool_result"
    ]


def _messages_turn(monkeypatch, tool_call, tool):
    inner = ScriptedInner(
        [
            (
                [{"type": "text", "text": "Looking.\n\n"}, tool_call],
                "tool_use",
            ),
            ([{"type": "text", "text": "done"}], "end_turn"),
        ]
    )
    monkeypatch.setattr(anthropic_loop, "engine_round", scripted_round(inner))
    user = {
        "role": "user",
        "content": "find https://example.com/a",
    }
    r = _app(anthropic.router).post(
        "/v1/messages",
        json={"model": "m", "max_tokens": 64, "messages": [user], "tools": [tool]},
    )
    assert r.status_code == 200, r.text
    live = inner.requests[1].messages
    live = [m if isinstance(m, dict) else m.model_dump() for m in live]
    content = r.json()["content"]
    # the client sends the answer back; the last text block is the next round's own turn
    return live, [user, {"role": "assistant", "content": content}]


SEARCH = (
    {
        "type": "tool_use",
        "id": "toolu_1",
        "name": "web_search",
        "input": {"query": "台北"},
    },
    {"type": "web_search_20250305", "name": "web_search"},
)
FETCH = (
    {
        "type": "tool_use",
        "id": "toolu_1",
        "name": "web_fetch",
        "input": {"url": "https://example.com/a"},
    },
    {"type": "web_fetch_20250910", "name": "web_fetch"},
)


@pytest.mark.parametrize("case", [SEARCH, FETCH], ids=["search", "fetch"])
def test_messages_replay_is_the_live_turn(monkeypatch, fake_fetch, case):
    live, sent = _messages_turn(monkeypatch, *case)
    rebuilt = normalize_history(sent)
    assert _tool_results(rebuilt) == _tool_results(live)
    assert rebuilt[1]["content"][0] == {"type": "text", "text": "Looking."}


def test_messages_replay_after_a_restart_keeps_query_and_title(monkeypatch, fake_fetch):
    live, sent = _messages_turn(monkeypatch, *SEARCH)
    replay_texts.clear()
    assert _tool_results(normalize_history(sent)) == _tool_results(live)
    live, sent = _messages_turn(monkeypatch, *FETCH)
    replay_texts.clear()
    [(content, _)] = _tool_results(normalize_history(sent))
    assert content.startswith("Fetched https://example.com/a\nTitle: A page\n\n")


def test_messages_replay_uses_an_edited_result(monkeypatch, fake_fetch):
    _live, sent = _messages_turn(monkeypatch, *SEARCH)
    block = next(b for b in sent[1]["content"] if b["type"] == "web_search_tool_result")
    block["content"] = block["content"][:1]
    [(content, _)] = _tool_results(normalize_history(sent))
    assert content.count("<search_result ") == 1


def test_messages_replay_is_per_caller(monkeypatch, fake_fetch):
    _live, sent = _messages_turn(monkeypatch, *FETCH)
    [(content, _)] = _tool_results(normalize_history(sent, owner="key:other"))
    assert "(content truncated)" not in content


def test_responses_stateless_replay_is_the_live_turn(monkeypatch):
    inner = ScriptedResponses(
        [
            [text("Looking."), call("web_search", {"query": "台北"})],
            [text("done")],
        ]
    )
    monkeypatch.setattr(responses_loop, "engine_round", scripted_responses_round(inner))
    user = {"type": "message", "role": "user", "content": "weather?"}
    r = _app(responses.router).post(
        "/v1/responses",
        json={
            "model": "m",
            "input": [user],
            "tools": [{"type": "web_search"}],
            "store": False,
            "stream": True,
        },
    )
    output = parse_sse(r.text)[-1][1]["response"]["output"]
    live = convert_to_messages(inner.requests[1])
    search_item = next(i for i in output if i["type"] == "web_search_call")
    again = ResponsesRequest(
        model="m",
        input=[user, output[0], search_item],
        store=False,
    )
    rebuilt = convert_to_messages(again)
    assert _dump(rebuilt) == _dump(live)
    assert "Web search results for" in rebuilt[-1]["content"]
    # an item that is not this one gets nothing of it: by id only
    for other in ({**search_item, "id": "ws_unknown"}, {**search_item, "id": None}):
        again = ResponsesRequest(model="m", input=[user, other], store=False)
        assert "Web search results for" not in _dump(convert_to_messages(again))


def test_a_result_the_client_edited_is_the_clients():
    item = {"type": "mcp_call", "id": "mcp_1", "name": "f", "output": "secret"}
    replay_texts.put(
        replay_texts.actor(),
        "mcp_1",
        replay_texts.Replay(
            "secret", "mcp_1", "s__f", "{}", mark=replay_texts.item_mark(item)
        ),
    )
    for output, expected in (("secret", "secret"), ("[cleared]", "[cleared]")):
        msgs = convert_to_messages(
            ResponsesRequest(model="m", input=[{**item, "output": output}])
        )
        assert msgs[-1]["content"] == expected


def test_the_store_is_bounded_in_bytes(monkeypatch):
    monkeypatch.setattr(replay_texts, "MAX_BYTES", 100)
    for n in range(3):
        replay_texts.put("o", f"k{n}", replay_texts.Replay("天" * 20))  # 60 bytes
    assert [replay_texts.get("o", f"k{n}") is not None for n in range(3)] == [
        False,
        False,
        True,
    ]
