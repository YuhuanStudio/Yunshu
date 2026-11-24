"""classify(exc) -> status / kind once, and what each protocol's envelope table makes of it (status and shape per failure).

The per-route byte golden (test_error_envelope_golden) pins chat / completions / Responses / Messages / Ollama; this adds the
pure classify table and the Gemini route, and states the rules rather than recording bytes: a memory refusal is 507, a too-long
prompt is 400 with its numbers, an unexpected error never leaks its text, a retryable status says so."""

from __future__ import annotations

import json

import pytest
from fastapi import HTTPException

from tests.support.wire_harness import Script, install
from yunshu_engine.memory_admission import MemoryAdmissionError, PromptTooLongError
from yunshu_gateway.error_envelope import EngineStreamError
from yunshu_gateway.wire.errors import (
    anthropic_error,
    classify,
    google_error,
    ollama_error,
    openai_error,
)

CASES = {
    "http_404": (lambda: HTTPException(404, "no such model"), 404, "other"),
    "http_429": (lambda: HTTPException(429, "slow down"), 429, "other"),
    "http_503": (
        lambda: HTTPException(503, {"error": {"message": "busy"}}),
        503,
        "other",
    ),
    "prompt_too_long": (lambda: PromptTooLongError(900, 100), 400, "prompt_too_long"),
    "memory_admission": (lambda: MemoryAdmissionError("no fit"), 507, "memory_limit"),
    "oom": (lambda: MemoryError("x"), 507, "oom"),
    "timeout": (lambda: TimeoutError("slow"), 504, "other"),
    "engine_stream": (lambda: EngineStreamError("boom"), 500, "engine"),
    "value_error": (lambda: ValueError("bad field"), 400, "other"),
    "unexpected": (lambda: RuntimeError("secret internals"), 500, "internal"),
}


@pytest.mark.parametrize("name", CASES)
def test_classify_status_and_kind(name):
    make, status, kind = CASES[name]
    info = classify(make())
    assert (info.status, info.kind) == (status, kind)


def test_classify_retryable_and_text():
    assert classify(HTTPException(429, "x")).retryable
    assert classify(HTTPException(503, "x")).retryable
    assert classify(TimeoutError()).retryable
    assert not classify(HTTPException(404, "x")).retryable
    assert (
        classify(HTTPException(503, {"error": {"message": "busy"}})).message == "busy"
    )
    pt = classify(PromptTooLongError(900, 100))
    assert (pt.prompt_tokens, pt.fits_tokens) == (900, 100)
    assert "900" in pt.message and "100" in pt.message
    assert "secret" not in classify(RuntimeError("secret internals")).message


@pytest.mark.parametrize("name", CASES)
def test_openai_envelope(name):
    make, status, kind = CASES[name]
    got_status, body = openai_error(make())
    assert got_status == status
    assert set(body) == {"error"}
    assert "secret" not in str(body)
    if kind in ("memory_limit", "oom"):
        assert body["error"]["type"] == "memory_error"
        assert body["error"]["code"] == (
            "memory_limit" if kind == "memory_limit" else "oom"
        )
    elif kind == "prompt_too_long":
        assert body["error"]["code"] == "context_length_exceeded"
    elif status < 500:
        assert body["error"]["type"] == "invalid_request_error"


@pytest.mark.parametrize("name", CASES)
def test_anthropic_envelope_is_typed_and_never_leaks(name):
    make, _, kind = CASES[name]
    status, body = anthropic_error(make())
    assert body["type"] == "error" and "type" in body["error"]
    assert "secret" not in str(body)
    if kind in ("memory_limit", "oom"):
        assert (status, body["error"]["type"]) == (507, "overloaded_error")
    elif kind == "prompt_too_long":
        assert status == 400


@pytest.mark.parametrize("name", CASES)
def test_ollama_error_is_a_status_and_a_message(name):
    make, status, kind = CASES[name]
    got_status, message = ollama_error(make())
    assert got_status == status and isinstance(message, str) and message
    assert "secret" not in message


GOOGLE = {
    "http_404": "NOT_FOUND",
    "http_429": "RESOURCE_EXHAUSTED",
    "http_503": "UNAVAILABLE",
    "prompt_too_long": "INVALID_ARGUMENT",
    "memory_admission": "RESOURCE_EXHAUSTED",
    "oom": "RESOURCE_EXHAUSTED",
    "timeout": "DEADLINE_EXCEEDED",
    "engine_stream": "INTERNAL",
    "value_error": "INVALID_ARGUMENT",
    "unexpected": "INTERNAL",
}


@pytest.mark.parametrize("name", CASES)
def test_google_envelope(name):
    make, status, _ = CASES[name]
    body = google_error(classify(make()))["error"]
    assert (body["code"], body["status"]) == (status, GOOGLE[name])
    assert "secret" not in body["message"]


class _Raising:
    exc: BaseException

    async def generate(self, *a, **kw):
        raise self.exc

    async def generate_stream(self, *a, **kw):
        raise self.exc
        yield  # pragma: no cover


GEMINI = {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]}


@pytest.mark.parametrize(
    "name", ["prompt_too_long", "memory_admission", "oom", "unexpected"]
)
def test_gemini_route_answers_with_the_google_table(monkeypatch, name):
    make, status, _ = CASES[name]
    client, eng = install(monkeypatch, Script(pieces=["a"]))
    eng.__class__ = type("R", (_Raising, eng.__class__), {})
    eng.exc = make()
    r = client.post("/v1beta/models/scripted:generateContent", json=GEMINI)
    assert r.status_code == status
    err = r.json()["error"]
    assert (err["code"], err["status"]) == (status, GOOGLE[name])
    assert "secret" not in r.text


@pytest.mark.parametrize(
    ("code", "status", "kind"),
    [
        ("memory_limit", 507, "memory_limit"),
        ("oom", 507, "oom"),
        ("context_length_exceeded", 400, "other"),
        ("internal_error", 500, "engine"),
        (None, 500, "engine"),
    ],
)
def test_a_folded_chat_error_keeps_its_kind(code, status, kind):
    """A protocol that folds the chat stream (Gemini) gets the error as an SSE chunk; the chunk's code survives."""
    info = classify(EngineStreamError("the engine said so", code=code))
    assert (info.status, info.kind) == (status, kind)


@pytest.mark.parametrize("name", ["prompt_too_long", "memory_admission"])
def test_gemini_stream_error_event_carries_the_same_status(monkeypatch, name):
    make, status, _ = CASES[name]
    client, eng = install(monkeypatch, Script(pieces=["a"]))
    eng.__class__ = type("R", (_Raising, eng.__class__), {})
    eng.exc = make()
    r = client.post(
        "/v1beta/models/scripted:streamGenerateContent?alt=sse", json=GEMINI
    )
    frames = [
        json.loads(b[5:]) for b in r.text.split("\r\n\r\n") if b.startswith("data:")
    ]
    assert frames[-1]["error"]["code"] == status
    assert frames[-1]["error"]["status"] == GOOGLE[name]
