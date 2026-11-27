"""Gemini and Ollama behind the real app (scripted engine): the same generation, the same tokens.

Every protocol reports the engine's prompt / completion counts; Gemini's candidates + thoughts
equal chat's completion_tokens, Ollama's eval_count equals it, and a stop sequence or a length cap
shows up in each dialect's own finish vocabulary.
"""

from __future__ import annotations

import json

import pytest

from tests.support.wire_harness import Script, install

MSG = [{"role": "user", "content": "hi"}]
GEMINI = {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]}


def _gemini(client, body=None, stream=False, model="scripted"):
    action = "streamGenerateContent?alt=sse" if stream else "generateContent"
    return client.post(f"/v1beta/models/{model}:{action}", json=body or GEMINI)


def _sse(text):
    return [json.loads(b[5:]) for b in text.split("\r\n\r\n") if b.startswith("data:")]


def test_gemini_generate_content_through_the_real_chat_route(monkeypatch):
    client, eng = install(monkeypatch, Script(pieces=["Hel", "lo", "!"]))
    r = _gemini(client)
    assert r.status_code == 200
    body = r.json()
    cand = body["candidates"][0]
    assert cand["content"]["parts"] == [{"text": "Hello!"}]
    assert cand["finishReason"] == "STOP"
    assert body["usageMetadata"] == {
        "promptTokenCount": 7,
        "candidatesTokenCount": 3,
        "totalTokenCount": 10,
        "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 7}],
        "candidatesTokensDetails": [{"modality": "TEXT", "tokenCount": 3}],
    }
    assert eng.calls  # the engine ran once, through the shared route


def test_gemini_stream_equals_non_stream(monkeypatch):
    client, _ = install(monkeypatch, Script(pieces=["a", "b", "c", "d"]))
    streamed = _sse(_gemini(client, stream=True).text)
    whole = _gemini(client).json()
    text = "".join(
        p["text"] for c in streamed for p in c["candidates"][0]["content"]["parts"]
    )
    assert text == "abcd" == whole["candidates"][0]["content"]["parts"][0]["text"]
    assert streamed[-1]["usageMetadata"] == whole["usageMetadata"]


def test_gemini_length_and_stop_finish_reasons(monkeypatch):
    client, _ = install(monkeypatch, Script(pieces=["one ", "two ", "three"]))
    capped = _gemini(
        client, {**GEMINI, "generationConfig": {"maxOutputTokens": 2}}
    ).json()
    assert capped["candidates"][0]["finishReason"] == "MAX_TOKENS"
    stopped = _gemini(
        client, {**GEMINI, "generationConfig": {"stopSequences": ["two"]}}
    ).json()
    assert stopped["candidates"][0]["finishReason"] == "STOP"
    assert "two" not in stopped["candidates"][0]["content"]["parts"][0]["text"]


def test_gemini_thoughts_are_counted_apart_and_hidden_by_default(monkeypatch):
    client, _ = install(
        monkeypatch,
        Script(pieces=[("think", "reasoning"), ("more", "reasoning"), "answer"]),
    )
    plain = _gemini(client).json()
    assert plain["candidates"][0]["content"]["parts"] == [{"text": "answer"}]
    um = plain["usageMetadata"]
    assert um["thoughtsTokenCount"] == 2 and um["candidatesTokenCount"] == 1
    assert um["totalTokenCount"] == um["promptTokenCount"] + 3
    shown = _gemini(
        client,
        {**GEMINI, "generationConfig": {"thinkingConfig": {"includeThoughts": True}}},
    ).json()
    parts = shown["candidates"][0]["content"]["parts"]
    assert parts[0] == {"text": "thinkmore", "thought": True}


def test_gemini_engine_error_is_a_google_error(monkeypatch):
    client, _ = install(monkeypatch, Script(pieces=["x", "y"], error_after=1))
    r = _gemini(client)
    assert r.status_code >= 500 and r.json()["error"]["status"] in (
        "INTERNAL",
        "UNAVAILABLE",
    )
    streamed = _sse(_gemini(client, stream=True).text)
    assert "error" in streamed[-1]


@pytest.mark.parametrize("stream", [False, True])
def test_every_protocol_reports_the_same_tokens(monkeypatch, stream):
    client, _ = install(monkeypatch, Script(pieces=["a", "b", "c"], prompt_tokens=11))
    chat = client.post(
        "/v1/chat/completions",
        json={"model": "m", "messages": MSG, "max_tokens": 9},
    ).json()["usage"]
    assert (chat["prompt_tokens"], chat["completion_tokens"]) == (11, 3)

    um = _gemini(client).json()["usageMetadata"]
    assert um["promptTokenCount"] == chat["prompt_tokens"]
    assert (
        um["candidatesTokenCount"] + um.get("thoughtsTokenCount", 0)
        == chat["completion_tokens"]
    )

    ol = client.post(
        "/api/chat", json={"model": "m", "messages": MSG, "stream": stream}
    )
    last = [json.loads(x) for x in ol.text.splitlines()][-1] if stream else ol.json()
    assert last["done"] and last["prompt_eval_count"] == chat["prompt_tokens"]
    assert last["eval_count"] == chat["completion_tokens"]

    resp = client.post(
        "/v1/responses", json={"model": "m", "input": "hi", "max_output_tokens": 9}
    ).json()["usage"]
    assert (resp["input_tokens"], resp["output_tokens"]) == (11, 3)
    msg = client.post(
        "/v1/messages",
        json={"model": "m", "messages": MSG, "max_tokens": 9},
    ).json()["usage"]
    assert (msg["input_tokens"], msg["output_tokens"]) == (11, 3)


def test_ollama_chat_runs_in_process_and_keeps_its_shape(monkeypatch):
    client, eng = install(monkeypatch, Script(pieces=["Hi", " there"]))
    r = client.post("/api/chat", json={"model": "m", "messages": MSG, "stream": False})
    j = r.json()
    assert j["message"] == {"role": "assistant", "content": "Hi there"}
    assert j["done"] and j["done_reason"] == "stop"
    assert eng.calls
