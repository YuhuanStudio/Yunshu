"""A client that drops a non-streaming request stops the generation.

The guard (chat.py's run_with_disconnect_guard) once covered only chat: completions, Responses and Messages
registered a cancel event but never polled for the disconnect, so a dropped client ran to max_tokens and
head-of-line-blocked the serial executor. Driven through the real routes: an ASGI client sends the request,
then an ``http.disconnect`` while a slow scripted engine is still generating; the engine stream must stop early and the request must end long before the script would."""

from __future__ import annotations

import asyncio
import time

import pytest

from tests.support.asgi_client import post_then_drop
from tests.support.wire_harness import Script, install

SLOW = Script(pieces=["w "] * 200, delay=0.05)  # 10 s if nothing stops it

CHAT = {
    "model": "m",
    "messages": [{"role": "user", "content": "hi"}],
    "max_tokens": 200,
}
BODIES = {
    "/v1/chat/completions": CHAT,
    "/v1/completions": {"model": "m", "prompt": "hi", "max_tokens": 200},
    "/v1/responses": {"model": "m", "input": "hi", "max_output_tokens": 200},
    "/v1/messages": {
        "model": "m",
        "max_tokens": 200,
        "messages": [{"role": "user", "content": "hi"}],
    },
}


CASES = [(p, BODIES[p]) for p in sorted(BODIES)] + [
    ("/v1/chat/completions", {**CHAT, "n": 2})
]


@pytest.mark.parametrize(
    "path,body", CASES, ids=[f"{p}-n{b.get('n', 1)}" for p, b in CASES]
)
def test_dropped_non_streaming_request_cancels_the_engine(monkeypatch, path, body):
    client, eng = install(monkeypatch, SLOW)
    t0 = time.monotonic()
    elapsed = asyncio.run(post_then_drop(client.app, path, body))
    assert elapsed < 5, (
        f"{path} kept generating after the client dropped ({elapsed:.1f}s)"
    )
    # the guard sets the cancel event or cancels the engine await; either way the stream stops early
    # the engine is handed the request's cancel event (a task cancel alone cannot stop a running GPU generate)
    assert all(c.get("cancel_event") is not None for c in eng.calls), (
        f"{path}: no cancel_event reached the engine"
    )
    assert eng.cancelled + eng.stopped_early == body.get("n", 1), (
        f"{path}: the engine ran to completion"
    )
    assert time.monotonic() - t0 < 8
