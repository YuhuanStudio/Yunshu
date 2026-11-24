"""The graceful-shutdown drain counter covers every generation route, Gemini's :action paths and
Ollama's /api/* included (a request is counted until its response starts, so the cases here are non-stream)."""

from __future__ import annotations

import threading
import time

import pytest

from tests.support.wire_harness import Script, install
from yunshu_gateway import guards

GEMINI = {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]}
CASES = [
    ("/v1beta/models/m:generateContent", GEMINI),
    (
        "/api/chat",
        {
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": False,
        },
    ),
    (
        "/v1/chat/completions",
        {"model": "m", "messages": [{"role": "user", "content": "hi"}]},
    ),
]


@pytest.mark.parametrize("path,body", CASES)
def test_request_in_flight_is_counted(monkeypatch, path, body):
    client, _ = install(monkeypatch, Script(pieces=["a", "b"], delay=0.6))
    seen: list[int] = []
    done = threading.Event()

    def poll():
        while not done.is_set():
            seen.append(guards.active.count)
            time.sleep(0.02)

    t = threading.Thread(target=poll, daemon=True)
    t.start()
    try:
        r = client.post(path, json=body)
    finally:
        done.set()
        t.join(2)
    assert r.status_code == 200
    assert max(seen) >= 1, f"{path} never counted as in flight"
