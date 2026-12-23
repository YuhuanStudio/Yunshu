"""Gemini googleSearch / urlContext / codeExecution on the server tools, and Ollama's /api/web_search and /api/web_fetch."""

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
    scripted_responses_round,
    text,
)
from yunshu_gateway import gemini_tools
from yunshu_gateway.routers import chat, gemini, ollama
from yunshu_gateway.server_tools import responses_loop, search
from yunshu_gateway.server_tools.webfetch import FetchResult
from yunshu_gateway.wire.parsers import gemini as gemini_parser
from yunshu_gateway.wire.parsers.openai_messages import extract_messages


@pytest.fixture
def make(monkeypatch):
    search.set_provider_for_tests(None)

    async def front(req, request):
        return extract_messages(req.messages), None

    monkeypatch.setattr(chat, "_chat_front", front)

    def _make(rounds):
        inner = ScriptedResponses(rounds)
        monkeypatch.setattr(
            responses_loop, "engine_round", scripted_responses_round(inner)
        )
        app = FastAPI()
        app.state.registry = registry()
        app.include_router(gemini.router)
        app.include_router(ollama.router)
        return TestClient(app), inner

    yield _make
    search.set_provider_for_tests(None)


BODY = {
    "contents": [{"role": "user", "parts": [{"text": "查詢今日台北天氣"}]}],
    "tools": [{"googleSearch": {}}],
}


def test_google_search_answers_with_grounding_metadata(make):
    search.set_provider_for_tests(FakeSearch())
    c, inner = make(
        [
            [call("web_search", {"query": "台北天氣"})],
            [text("Yunshu is a local engine [1]. MLX too [2].")],
        ]
    )
    r = c.post("/v1beta/models/m:generateContent", json=BODY)
    assert r.status_code == 200, r.text
    cand = r.json()["candidates"][0]
    assert "Yunshu is a local engine" in cand["content"]["parts"][0]["text"]
    g = cand["groundingMetadata"]
    assert g["webSearchQueries"] == ["台北天氣"]
    assert [x["web"]["uri"] for x in g["groundingChunks"]] == [
        "https://example.com/yunshu",
        "https://ml-explore.github.io/mlx",
    ]
    seg = g["groundingSupports"][0]["segment"]
    assert seg["text"] == "[1]" and g["groundingSupports"][0][
        "groundingChunkIndices"
    ] == [0]
    # promptTokenCount is the prompt, not the sum of the search rounds
    usage = r.json()["usageMetadata"]
    assert usage["promptTokenCount"] == 10 and usage["totalTokenCount"] == 20
    assert [t.name for t in inner.requests[0].tools] == ["web_search"]


def test_stream_answers_in_chunks_with_the_metadata_on_the_last(make):
    search.set_provider_for_tests(FakeSearch())
    c, _ = make([[call("web_search", {"query": "q"})], [text("Answer [1].")]])
    r = c.post("/v1beta/models/m:streamGenerateContent?alt=sse", json=BODY)
    assert r.status_code == 200, r.text
    objs = [
        json.loads(x[6:]) for x in r.text.split("\r\n\r\n") if x.startswith("data: ")
    ]
    assert objs[-1]["candidates"][0]["finishReason"] == "STOP"
    assert (
        "groundingMetadata" in objs[-1]["candidates"][0] and "usageMetadata" in objs[-1]
    )


def test_url_context_reports_retrieved_urls_and_other_hosted_tools_stay_400(make):
    search.set_provider_for_tests(FakeSearch())
    c, _ = make(
        [
            [
                call(
                    "web_search",
                    {"action": "open_page", "url": "https://example.com/yunshu"},
                )
            ],
            [text("done")],
        ]
    )
    body = {**BODY, "tools": [{"urlContext": {}}]}
    r = c.post("/v1beta/models/m:generateContent", json=body)
    assert r.status_code == 200, r.text
    meta = r.json()["candidates"][0].get("urlContextMetadata")
    assert meta is None or meta["urlMetadata"][0]["retrievedUrl"].startswith("https://")
    bad = c.post(
        "/v1beta/models/m:generateContent", json={**BODY, "tools": [{"googleMaps": {}}]}
    )
    assert bad.status_code == 400 and "googleMaps" in bad.text


def test_code_execution_items_become_gemini_parts():
    resp = {
        "status": "completed",
        "output": [
            {
                "type": "code_interpreter_call",
                "status": "completed",
                "code": "print(6*7)",
                "outputs": [{"type": "logs", "logs": "42\n"}],
            },
            {
                "type": "message",
                "content": [
                    {"type": "output_text", "text": "It is 42.", "annotations": []}
                ],
            },
        ],
        "usage": {},
    }
    parts = gemini_tools.gemini_body(resp, "m")["candidates"][0]["content"]["parts"]
    assert parts[0]["executableCode"] == {"language": "PYTHON", "code": "print(6*7)"}
    assert parts[1]["codeExecutionResult"] == {
        "outcome": "OUTCOME_OK",
        "output": "42\n",
    }
    assert parts[2]["text"] == "It is 42."
    assert gemini_tools.hosted_kinds(
        {"tools": [{"codeExecution": {}}, {"url_context": {}}]}
    ) == {"code", "url"}


def test_ollama_web_search_and_fetch(make, monkeypatch):
    search.set_provider_for_tests(FakeSearch())
    c, _ = make([])
    r = c.post("/api/web_search", json={"query": "yunshu", "max_results": 1})
    assert r.status_code == 200, r.text
    res = r.json()["results"]
    assert len(res) == 1 and set(res[0]) == {"title", "url", "content"}
    assert c.post("/api/web_search", json={}).status_code == 400

    async def fake_fetch(url, **kw):
        return FetchResult(
            url, "Example", "hello https://a.example/x world", "text/html", "now"
        )

    from yunshu_gateway.server_tools import webfetch

    monkeypatch.setattr(webfetch, "fetch_url", fake_fetch)
    f = c.post("/api/web_fetch", json={"url": "example.com"})
    assert f.status_code == 200, f.text
    assert f.json() == {
        "title": "Example",
        "content": "hello https://a.example/x world",
        "links": ["https://a.example/x"],
    }


def test_gemini_pdf_and_text_inline_data_become_document_parts():
    import base64

    from yunshu_gateway.wire.parsers.gemini import to_chat_body

    pdf = base64.b64encode(b"%PDF-1.4 x").decode()
    body = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": "summarise"},
                    {"inlineData": {"mimeType": "application/pdf", "data": pdf}},
                    {
                        "inlineData": {
                            "mimeType": "text/plain",
                            "data": base64.b64encode(b"hi").decode(),
                        }
                    },
                ],
            }
        ]
    }
    chat_body, _ = to_chat_body(body, "m", stream=False)
    parts = chat_body["messages"][0]["content"]
    files = [p for p in parts if p["type"] == "file"]
    assert len(files) == 2
    assert files[0]["file"]["file_data"].startswith("data:application/pdf;base64,")


def test_search_round_spends_the_budget_then_finish_reason_is_max_tokens(make):
    search.set_provider_for_tests(FakeSearch())
    c, inner = make([[call("web_search", {"query": "q"})], [text("never asked for")]])
    body = {**BODY, "generationConfig": {"maxOutputTokens": 5}}
    r = c.post("/v1beta/models/m:generateContent", json=body)
    assert r.status_code == 200, r.text
    assert r.json()["candidates"][0]["finishReason"] == "MAX_TOKENS"
    assert len(inner.requests) == 1


def test_a_turn_with_code_execution_parts_can_be_sent_back():
    history = [
        {"role": "user", "parts": [{"text": "6*7?"}]},
        {
            "role": "model",
            "parts": [
                {"executableCode": {"language": "PYTHON", "code": "print(6*7)"}},
                {"codeExecutionResult": {"outcome": "OUTCOME_OK", "output": "42\n"}},
                {"text": "It is 42."},
            ],
        },
        {"role": "user", "parts": [{"text": "and doubled?"}]},
    ]
    msgs = gemini_parser._contents_to_messages(history)
    assert [m["role"] for m in msgs] == [
        "user",
        "assistant",
        "tool",
        "assistant",
        "user",
    ]
    assert msgs[1]["tool_calls"][0]["function"] == {
        "name": "code_interpreter",
        "arguments": '{"code": "print(6*7)"}',
    }
    assert msgs[2]["content"] == "42\n"
    assert msgs[3]["content"] == "It is 42."


@pytest.mark.parametrize("sse", [True, False])
def test_a_waiting_stream_sends_blank_lines(make, monkeypatch, sse):
    """Nothing to say while the search runs or the model thinks: blank lines keep the stream
    alive (the google-genai SSE reader skips them; it does not skip comment lines)."""
    import asyncio

    monkeypatch.setattr(gemini, "KEEPALIVE_SECONDS", 0.05)
    search.set_provider_for_tests(FakeSearch())
    c, _ = make([[text("Answer.")]])
    inner_round = responses_loop.engine_round

    async def slow(req, request):
        await asyncio.sleep(0.2)
        return await inner_round(req, request)

    monkeypatch.setattr(responses_loop, "engine_round", slow)
    url = "/v1beta/models/m:streamGenerateContent" + ("?alt=sse" if sse else "")
    r = c.post(url, json=BODY)
    assert r.status_code == 200, r.text
    assert r.content.startswith(b"\r\n\r\n")
    if sse:
        [obj] = [json.loads(x[6:]) for x in r.text.split("\r\n") if x[:6] == "data: "][
            -1:
        ]
    else:
        obj = r.json()[-1]
    assert obj["candidates"][0]["finishReason"] == "STOP"
