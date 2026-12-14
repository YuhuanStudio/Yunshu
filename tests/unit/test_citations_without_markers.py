"""A reply that used search results always carries its sources, even when the model wrote no [n]
marker: every dialect, streamed and not (fake model that never writes a marker)."""

from __future__ import annotations

import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.support.gateway_registry import registry
from tests.support.server_tools_helpers import FakeSearch, ScriptedInner, scripted_round
from tests.support.server_tools_responses_helpers import (
    ScriptedResponses,
    parse_sse,
    scripted_responses_round,
)
from tests.support.server_tools_responses_helpers import call as rcall
from tests.support.server_tools_responses_helpers import text as rtext
from yunshu_gateway.routers import anthropic, chat, gemini, responses
from yunshu_gateway.server_tools import anthropic_loop, responses_loop, search
from yunshu_gateway.wire.parsers.openai_messages import extract_messages

ANSWER = "17C and patchy rain in Taipei."
URLS = ["https://example.com/yunshu", "https://ml-explore.github.io/mlx"]


@pytest.fixture
def client(monkeypatch):
    search.set_provider_for_tests(FakeSearch())

    async def front(req, request):
        return extract_messages(req.messages), None

    monkeypatch.setattr(chat, "_chat_front", front)
    inner = ScriptedResponses([[rcall("web_search", {"query": "q"})], [rtext(ANSWER)]])
    monkeypatch.setattr(responses_loop, "engine_round", scripted_responses_round(inner))
    a_inner = ScriptedInner(
        [
            (
                [
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "web_search",
                        "input": {"query": "q"},
                    }
                ],
                "tool_use",
            ),
            ([{"type": "text", "text": ANSWER}], "end_turn"),
        ]
    )
    monkeypatch.setattr(anthropic_loop, "engine_round", scripted_round(a_inner))
    app = FastAPI()
    app.state.registry = registry()
    for r in (chat.router, responses.router, anthropic.router):
        app.include_router(r, prefix="/v1")
    app.include_router(gemini.router)
    yield TestClient(app)
    search.set_provider_for_tests(None)


def test_chat_non_stream(client):
    r = client.post(
        "/v1/chat/completions",
        json={
            "model": "m",
            "messages": [{"role": "user", "content": "weather"}],
            "web_search_options": {},
        },
    )
    msg = r.json()["choices"][0]["message"]
    assert msg["content"] == ANSWER
    anns = [a["url_citation"] for a in msg["annotations"]]
    assert [a["url"] for a in anns] == URLS
    assert all(a["start_index"] == a["end_index"] == len(ANSWER) for a in anns)


def test_chat_stream(client):
    r = client.post(
        "/v1/chat/completions",
        json={
            "model": "m",
            "stream": True,
            "messages": [{"role": "user", "content": "weather"}],
            "web_search_options": {},
        },
    )
    chunks = [
        json.loads(ln[6:])
        for ln in r.text.split("\n")
        if ln.startswith("data: ") and ln != "data: [DONE]"
    ]
    content = "".join(
        c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"]
    )
    ann = [
        c["choices"][0]["delta"]["annotations"]
        for c in chunks
        if c["choices"] and "annotations" in c["choices"][0]["delta"]
    ]
    assert content == ANSWER and len(ann) == 1
    assert [a["url_citation"]["url"] for a in ann[0]] == URLS
    assert all(a["url_citation"]["end_index"] == len(ANSWER) for a in ann[0])


def _resp_body(**kw):
    return {
        "model": "m",
        "input": "weather",
        "tools": [{"type": "web_search"}],
        "store": False,
        **kw,
    }


def test_responses_non_stream(client):
    m = client.post("/v1/responses", json=_resp_body()).json()
    part = m["output"][-1]["content"][0]
    assert [a["url"] for a in part["annotations"]] == URLS
    assert all(a["type"] == "url_citation" for a in part["annotations"])
    assert all(
        a["start_index"] == a["end_index"] == len(ANSWER) for a in part["annotations"]
    )


def test_responses_stream(client):
    evs = parse_sse(client.post("/v1/responses", json=_resp_body(stream=True)).text)
    added = [d["annotation"] for n, d in evs if n.endswith("annotation.added")]
    assert [a["url"] for a in added] == URLS
    done = [d for n, d in evs if n == "response.completed"][0]["response"]
    assert [a["url"] for a in done["output"][-1]["content"][0]["annotations"]] == URLS


def _msg_body(**kw):
    return {
        "model": "m",
        "max_tokens": 256,
        "messages": [{"role": "user", "content": "weather"}],
        "tools": [{"type": "web_search_20250305", "name": "web_search"}],
        **kw,
    }


def test_messages_non_stream(client):
    m = client.post("/v1/messages", json=_msg_body()).json()
    kinds = [b["type"] for b in m["content"]]
    assert kinds == ["server_tool_use", "web_search_tool_result", "text"]
    cit = m["content"][-1]["citations"]
    assert [c["url"] for c in cit] == URLS
    assert all(c["type"] == "web_search_result_location" for c in cit)


def test_messages_stream(client):
    with client.stream("POST", "/v1/messages", json=_msg_body(stream=True)) as r:
        raw = r.read().decode()
    events = [json.loads(b.split("\n")[1][6:]) for b in raw.strip().split("\n\n") if b]
    cit = [
        e["delta"]["citation"]["url"]
        for e in events
        if e["type"] == "content_block_delta"
        and e["delta"]["type"] == "citations_delta"
    ]
    assert cit == URLS


GEM = {
    "contents": [{"role": "user", "parts": [{"text": "weather"}]}],
    "tools": [{"googleSearch": {}}],
}


def test_gemini_non_stream(client):
    cand = client.post("/v1beta/models/m:generateContent", json=GEM).json()[
        "candidates"
    ][0]
    assert [
        c["web"]["uri"] for c in cand["groundingMetadata"]["groundingChunks"]
    ] == URLS


def test_gemini_stream(client):
    r = client.post("/v1beta/models/m:streamGenerateContent?alt=sse", json=GEM)
    objs = [
        json.loads(x[6:]) for x in r.text.split("\r\n\r\n") if x.startswith("data: ")
    ]
    g = objs[-1]["candidates"][0]["groundingMetadata"]
    assert [c["web"]["uri"] for c in g["groundingChunks"]] == URLS
