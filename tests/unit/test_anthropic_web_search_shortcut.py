"""Claude Code WebSearch shortcut (SPEC-47 L125, omlx 6e8d36a7 parity): the nested
/v1/messages request that carries the web_search_* tool and the
"Perform a web search for the query: ..." prompt is answered by the configured
provider directly — no model round. Fakes only: no weights, no network."""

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
from yunshu_gateway.routers import anthropic
from yunshu_gateway.server_tools import anthropic_loop, search
from yunshu_gateway.server_tools.search import SearchError, SearchResult
from yunshu_gateway.wire.parsers.anthropic import AnthropicMessage

WS = {"type": "web_search_20250305", "name": "web_search", "max_uses": 3}
PROMPT = "Perform a web search for the query: yunshu docs"


@pytest.fixture
def make(monkeypatch):
    """client(rounds) -> (TestClient, ScriptedInner); inner.requests stays empty
    when no model round ran."""
    search.set_provider_for_tests(None)

    def _make(rounds):
        inner = ScriptedInner(rounds)
        monkeypatch.setattr(anthropic_loop, "engine_round", scripted_round(inner))
        app = FastAPI()
        app.state.registry = registry()
        app.include_router(anthropic.router, prefix="/v1")
        return TestClient(app), inner

    yield _make
    search.set_provider_for_tests(None)


def body(messages, tools=(WS,), **kw):
    return {
        "model": "m",
        "max_tokens": 256,
        "messages": messages,
        "tools": list(tools),
        **kw,
    }


def sse_events(raw: str):
    return [
        (blk.split("\n")[0][7:], json.loads(blk.split("\n")[1][6:]))
        for blk in raw.strip().split("\n\n")
    ]


def test_non_stream_answered_by_the_provider_without_a_model_round(make):
    fake = FakeSearch()
    search.set_provider_for_tests(fake)
    c, inner = make([])
    r = c.post("/v1/messages", json=body([{"role": "user", "content": PROMPT}]))
    assert r.status_code == 200
    assert inner.requests == []  # the whole model round is skipped
    m = r.json()
    assert [b["type"] for b in m["content"]] == [
        "server_tool_use",
        "web_search_tool_result",
        "text",
    ]
    stu, result, text_block = m["content"]
    assert stu["name"] == "web_search"
    assert stu["input"] == {"query": "yunshu docs"}
    assert stu["id"].startswith("srvtoolu_")
    assert result["tool_use_id"] == stu["id"]
    assert [x["url"] for x in result["content"]] == [
        "https://example.com/yunshu",
        "https://ml-explore.github.io/mlx",
    ]
    assert result["content"][0]["encrypted_content"]  # the loop's own result builder
    # Claude Code keeps only title+url from the result blocks: the text block
    # carries them (with the snippet) for display.
    assert "Yunshu\nhttps://example.com/yunshu" in text_block["text"]
    assert m["stop_reason"] == "end_turn"
    assert m["usage"] == {
        "input_tokens": 0,
        "output_tokens": 0,
        "server_tool_use": {"web_search_requests": 1},
    }
    assert fake.calls[0]["query"] == "yunshu docs"  # the configured provider ran


def test_stream_answers_with_the_sse_envelope_without_a_model_round(make):
    search.set_provider_for_tests(FakeSearch())
    c, inner = make([])
    with c.stream(
        "POST",
        "/v1/messages",
        json=body([{"role": "user", "content": PROMPT}], stream=True),
    ) as r:
        raw = r.read().decode()
    assert inner.requests == []
    events = sse_events(raw)
    names = [n for n, _ in events]
    assert names[0] == "message_start"
    assert names[-2:] == ["message_delta", "message_stop"]
    starts = [
        (e["index"], e["content_block"]["type"])
        for n, e in events
        if n == "content_block_start"
    ]
    assert starts == [
        (0, "server_tool_use"),
        (1, "web_search_tool_result"),
        (2, "text"),
    ]
    assert [e["index"] for n, e in events if n == "content_block_stop"] == [0, 1, 2]
    deltas = [e for n, e in events if n == "content_block_delta" and e["index"] == 0]
    assert json.loads("".join(d["delta"]["partial_json"] for d in deltas)) == {
        "query": "yunshu docs"
    }
    td = [e for n, e in events if n == "content_block_delta" and e["index"] == 2]
    assert "Yunshu" in td[0]["delta"]["text"]
    last = events[-2][1]
    assert last["delta"]["stop_reason"] == "end_turn"
    assert last["usage"]["server_tool_use"]["web_search_requests"] == 1


def test_a_different_prompt_keeps_the_model_driven_loop(make):
    search.set_provider_for_tests(FakeSearch())
    c, inner = make([([{"type": "text", "text": "Yunshu is local."}], "end_turn")])
    r = c.post(
        "/v1/messages",
        json=body([{"role": "user", "content": "tell me about yunshu"}]),
    )
    assert r.status_code == 200
    assert len(inner.requests) == 1  # the model ran: only Claude Code's call shortens
    assert "Yunshu is local." in r.json()["content"][0]["text"]


def test_provider_error_answers_the_anthropic_error_enum(make):
    search.set_provider_for_tests(
        FakeSearch(error=SearchError("rate_limited", "provider is busy"))
    )
    c, inner = make([])
    r = c.post("/v1/messages", json=body([{"role": "user", "content": PROMPT}]))
    assert r.status_code == 200
    assert inner.requests == []
    m = r.json()
    assert m["content"][1]["content"] == {
        "type": "web_search_tool_result_error",
        "error_code": "too_many_requests",
    }
    assert m["content"][2]["text"] == "Web search failed: provider is busy"


def test_domain_rules_apply_path_prefixes(make):
    results = [
        SearchResult("Docs", "https://example.com/docs/page", "d", None),
        SearchResult("Other", "https://example.com/other", "o", None),
        SearchResult("Elsewhere", "https://example.org/x", "e", None),
    ]
    search.set_provider_for_tests(FakeSearch(results=results))
    c, inner = make([])
    tool = dict(WS, allowed_domains=["example.com/docs"])
    r = c.post(
        "/v1/messages",
        json=body([{"role": "user", "content": PROMPT}], tools=(tool,)),
    )
    assert inner.requests == []
    urls = [x["url"] for x in r.json()["content"][1]["content"]]
    assert urls == ["https://example.com/docs/page"]


def test_blocked_domains_stay_at_least_as_strict_as_the_loop(make):
    # The runtime's domain filter is host-only (the netguard semantics the
    # model-driven loop uses too): blocking example.com/other drops the whole
    # host, and the shortcut's path-prefix rules only ever narrow further.
    results = [
        SearchResult("Docs", "https://example.com/docs/page", "d", None),
        SearchResult("Other", "https://example.com/other", "o", None),
        SearchResult("Elsewhere", "https://example.org/x", "e", None),
    ]
    search.set_provider_for_tests(FakeSearch(results=results))
    c, inner = make([])
    tool = dict(WS, blocked_domains=["example.com/other"])
    r = c.post(
        "/v1/messages",
        json=body([{"role": "user", "content": PROMPT}], tools=(tool,)),
    )
    assert inner.requests == []
    urls = [x["url"] for x in r.json()["content"][1]["content"]]
    assert urls == ["https://example.org/x"]


def test_query_extraction_only_the_exact_prompt():
    from yunshu_gateway.server_tools.anthropic_web_search import _search_query

    assert (
        _search_query([AnthropicMessage(role="user", content=PROMPT)]) == "yunshu docs"
    )
    assert (
        _search_query(
            [AnthropicMessage(role="user", content=[{"type": "text", "text": PROMPT}])]
        )
        == "yunshu docs"
    )
    assert (
        _search_query(
            [AnthropicMessage(role="user", content="Perform a web search for x")]
        )
        == ""
    )
    assert _search_query([AnthropicMessage(role="assistant", content=PROMPT)]) == ""
    assert _search_query([]) == ""


def test_the_query_stays_out_of_the_log(make, caplog):
    import logging

    search.set_provider_for_tests(FakeSearch())
    c, _ = make([])
    ask = {
        "role": "user",
        "content": "Perform a web search for the query: very private matter",
    }
    with caplog.at_level(logging.INFO):
        assert c.post("/v1/messages", json=body([ask])).status_code == 200
    assert "web_search shortcut" in caplog.text
    assert "very private matter" not in caplog.text
