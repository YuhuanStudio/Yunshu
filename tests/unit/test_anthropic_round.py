"""anthropic_round: a prepared round, driven by the caller, writes the same stream as the route."""

from __future__ import annotations

import re

from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient

from tests.support.engine_stub import chunk, loaded_engine
from tests.support.gateway_registry import registry, set_engine
from yunshu_gateway.routers import anthropic
from yunshu_gateway.wire.encoders.anthropic import to_sse
from yunshu_gateway.wire.parsers.anthropic import AnthropicMessagesRequest

BODY = {
    "model": "m",
    "max_tokens": 16,
    "messages": [{"role": "user", "content": "hi"}],
    "stream": True,
}


def _norm(text: str) -> str:
    text = text.replace(
        ": keep-alive\n\n", ""
    )  # the route wraps the stream in a keepalive
    return re.sub(r"(msg|toolu)_[0-9a-f]{24}", r"\1_ID", text)


def test_round_stream_equals_route_stream(monkeypatch):
    monkeypatch.setenv("YUNSHU_AUTH_DISABLED", "true")
    engine = loaded_engine("round-test")
    seen = []

    async def generate_stream(messages=None, prompt=None, **kw):
        seen.append(kw)
        yield chunk(text="Hel", new_text="Hel", prompt_tokens=4, completion_tokens=1)
        yield chunk(
            text="Hello",
            new_text="lo",
            prompt_tokens=4,
            completion_tokens=2,
            finished=True,
            finish_reason="stop",
        )

    engine.generate_stream = generate_stream
    app = FastAPI()
    app.state.registry = registry()
    app.include_router(anthropic.router, prefix="/v1")

    @app.post("/round")
    async def round_route(req: AnthropicMessagesRequest, request: Request):
        rnd = await anthropic.anthropic_round(req, request)
        assert rnd.response is None and rnd.meta.model == "m"

        async def body():
            try:
                async for ev in rnd.events:
                    for d in rnd.encoder.feed(ev, rnd.events.state):
                        yield to_sse(d)
                for d in rnd.encoder.finish(rnd.events.state):
                    yield to_sse(d)
                yield to_sse(rnd.encoder.message_stop())
            finally:
                await rnd.aclose()

        return StreamingResponse(body(), media_type="text/event-stream")

    set_engine(engine)
    try:
        client = TestClient(app)
        viaroute = client.post("/v1/messages", json=BODY)
        viaround = client.post("/round", json=BODY)
    finally:
        set_engine(None)
    assert viaroute.status_code == viaround.status_code == 200, viaround.text
    assert _norm(viaround.text) == _norm(viaroute.text)
    assert "message_stop" in viaround.text and len(seen) == 2
