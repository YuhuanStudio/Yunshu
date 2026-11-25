"""A dropped client stops the engine on the Gemini and Ollama routes too (non-stream and stream).

Same drive as test_disconnect_guard: a slow scripted engine, an ASGI client that sends then disconnects."""

from __future__ import annotations

import asyncio

import pytest

from tests.support.asgi_client import post_then_drop
from tests.support.wire_harness import Script, install

SLOW = Script(pieces=["w "] * 200, delay=0.05)  # 10 s if nothing stops it

CASES = {
    "gemini-generate": (
        "/v1beta/models/m:generateContent",
        {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]},
    ),
    "gemini-stream": (
        "/v1beta/models/m:streamGenerateContent",
        {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]},
    ),
    "ollama-chat": (
        "/api/chat",
        {
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": False,
        },
    ),
    "ollama-chat-stream": (
        "/api/chat",
        {"model": "m", "messages": [{"role": "user", "content": "hi"}], "stream": True},
    ),
    "ollama-generate": (
        "/api/generate",
        {"model": "m", "prompt": "hi", "stream": False},
    ),
    "ollama-generate-stream": (
        "/api/generate",
        {"model": "m", "prompt": "hi", "stream": True},
    ),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_dropped_client_stops_engine(monkeypatch, name):
    path, body = CASES[name]
    client, eng = install(monkeypatch, SLOW)
    elapsed = asyncio.run(post_then_drop(client.app, path, body))
    assert eng.calls, f"{name}: the engine was never called (route not reached)"
    assert elapsed < 5, (
        f"{name} kept generating after the client dropped ({elapsed:.1f}s)"
    )
    assert eng.cancelled + eng.stopped_early == len(eng.calls), (
        f"{name}: the engine ran to completion"
    )
