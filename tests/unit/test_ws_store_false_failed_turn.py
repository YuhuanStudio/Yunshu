"""Responses WebSocket ``store: false``: a failed turn keeps the last good response.

A turn that fails (or is cancelled) after ``response.created`` never reaches the store; it
must not push the last completed ``store: false`` response out of the socket's cache, or the
client's next turn (chained off that response) is a 404.
"""

from __future__ import annotations

import json
import time
from types import SimpleNamespace

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.testclient import TestClient

from tests.support.gateway_registry import registry
from yunshu_gateway import stored_responses
from yunshu_gateway.responses_context import ContextError
from yunshu_gateway.routers import stream_ws
from yunshu_gateway.streaming import ClosingStreamingResponse as StreamingResponse
from yunshu_gateway.wire.responses_dialect import apply_previous_response_chain


def test_responses_ws_store_false_failed_turn_keeps_last_good_response():
    app = FastAPI()
    app.state.registry = registry()
    app.include_router(stream_ws.router)
    seq = iter(range(1, 100))

    @app.post("/v1/responses")
    async def create(request: Request):
        body = await request.json()
        prev = body.get("previous_response_id")
        if prev and stored_responses.get_stored_response(prev) is None:
            return JSONResponse(
                {
                    "error": {
                        "message": "not found",
                        "code": "previous_response_not_found",
                    }
                },
                status_code=404,
            )
        rid = f"resp_wsf_{next(seq)}"
        failing = body.get("input") == "fail"
        if body.get("store") and not failing:
            stored_responses.store_response(rid, {"id": rid})
        created = {"type": "response.created", "response": {"id": rid}}
        end = {
            "type": "response.failed" if failing else "response.completed",
            "response": {"id": rid, "store": body.get("store")},
        }

        async def gen():
            yield "event: response.created\ndata: " + json.dumps(created) + "\n\n"
            yield f"event: {end['type']}\ndata: " + json.dumps(end) + "\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    def turn(ws, prev=None, text="x"):
        msg = {"type": "response.create", "model": "m", "input": text, "store": False}
        if prev:
            msg["previous_response_id"] = prev
        ws.send_text(json.dumps(msg))
        out = [json.loads(ws.receive_text())]
        while out[-1]["type"] == "response.created":
            out.append(json.loads(ws.receive_text()))
        return out[-1]

    with TestClient(app) as c, c.websocket_connect("/v1/responses") as ws:
        good = turn(ws)["response"]["id"]
        assert turn(ws, good, "fail")["type"] == "response.failed"
        time.sleep(0.3)  # the failed job's cleanup runs after its last event
        assert stored_responses.get_stored_response(good) is not None
        third = turn(ws, good)
        assert third["type"] == "response.completed", third


def test_responses_ws_store_false_chains_past_two_turns():
    """Every hop holds only its own input, so all of them must live as long as the socket."""
    app = FastAPI()
    app.state.registry = registry()
    app.include_router(stream_ws.router)
    seq = iter(range(1, 100))

    @app.post("/v1/responses")
    async def create(request: Request):
        body = await request.json()
        req = SimpleNamespace(
            previous_response_id=body.get("previous_response_id"), instructions=None
        )
        try:
            history = apply_previous_response_chain(req, [], request)
        except ContextError as exc:
            return JSONResponse(
                {"error": {"message": str(exc)}}, status_code=exc.status
            )
        rid = f"resp_chain_{next(seq)}"
        stored_responses.store_response(
            rid,
            {
                "id": rid,
                "previous_response_id": req.previous_response_id,
                "_input_messages": [{"role": "user", "content": body["input"]}],
                "output": [],
            },
        )
        end = {
            "type": "response.completed",
            "response": {"id": rid, "store": False, "metadata": {"n": len(history)}},
        }

        async def gen():
            yield f"event: response.completed\ndata: {json.dumps(end)}\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    ids: list[str] = []
    with TestClient(app) as c, c.websocket_connect("/v1/responses") as ws:
        for n in range(4):
            msg = {"type": "response.create", "model": "m", "input": f"turn {n}"}
            msg["store"] = False
            if ids:
                msg["previous_response_id"] = ids[-1]
            ws.send_text(json.dumps(msg))
            out = json.loads(ws.receive_text())
            assert out["type"] == "response.completed", out
            assert out["response"]["metadata"]["n"] == n
            ids.append(out["response"]["id"])
            time.sleep(0.2)  # the job's cleanup runs after its last event
    time.sleep(0.3)
    assert [stored_responses.get_stored_response(i) for i in ids] == [None] * 4


def test_one_socket_holds_a_bounded_share_of_the_store(monkeypatch):
    from yunshu_gateway import ws_transport

    monkeypatch.setattr(ws_transport, "_MAX_EPHEMERAL", 2)
    session = ws_transport.Connection.__new__(ws_transport.Connection)
    session._ephemeral_ids = []
    for n in range(4):
        rid = f"resp_share_{n}"
        stored_responses.store_response(rid, {"id": rid})
        session._keep_ephemeral(rid)
    held = [stored_responses.get_stored_response(f"resp_share_{n}") for n in range(4)]
    assert [h is not None for h in held] == [False, False, True, True]
    session._drop_ephemeral()
