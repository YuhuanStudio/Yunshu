"""responses_round: a prepared round, driven by the caller, writes the same stream as the route."""

from __future__ import annotations

import re

from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient

from tests.support.engine_stub import chunk, loaded_engine
from tests.support.gateway_registry import registry, set_engine
from yunshu_gateway.routers import responses
from yunshu_gateway.wire.encoders.responses import to_sse
from yunshu_gateway.wire.parsers.responses import ResponsesRequest

BODY = {"model": "m", "input": "hi", "max_output_tokens": 16, "stream": True}


def _norm(text: str) -> str:
    text = text.replace(": keep-alive\n\n", "")
    text = re.sub(r"(resp|msg|rs|fc|call)[-_][0-9a-f]{8,24}", r"\1-ID", text)
    return re.sub(r'"(created_at|completed_at)": \d+', r'"\1": 0', text)


def test_round_stream_equals_route_stream(monkeypatch):
    monkeypatch.setenv("YUNSHU_AUTH_DISABLED", "true")
    engine = loaded_engine("responses-round-test")

    async def generate_stream(messages=None, prompt=None, **kw):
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
    app.include_router(responses.router, prefix="/v1")

    @app.post("/round")
    async def round_route(req: ResponsesRequest, request: Request):
        rnd = await responses.responses_round(req, request)
        assert rnd.response is None and rnd.meta.model == "m"

        async def body():
            try:
                for d in rnd.encoder.start():
                    yield to_sse(d)
                async for ev in rnd.events:
                    for d in rnd.encoder.feed(ev, rnd.events.state):
                        yield to_sse(d)
                for d in rnd.encoder.finish(rnd.events.state):
                    yield to_sse(d)
                rnd.complete()
                yield "data: [DONE]\n\n"
            finally:
                await rnd.aclose()

        return StreamingResponse(body(), media_type="text/event-stream")

    set_engine(engine)
    try:
        client = TestClient(app)
        viaroute = client.post("/v1/responses", json=BODY)
        viaround = client.post("/round", json=BODY)
    finally:
        set_engine(None)
    assert viaroute.status_code == viaround.status_code == 200, viaround.text
    assert _norm(viaround.text) == _norm(viaroute.text)
    assert "response.completed" in viaround.text
