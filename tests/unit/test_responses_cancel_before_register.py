"""A background response cancelled between the runner's check and the tracker registration is
cancelled for the engine too: its generation must start with the cancel event already set."""

import asyncio

from yunshu_gateway import stored_responses


def test_a_stored_cancel_reaches_the_engine_cancel_event(monkeypatch):
    monkeypatch.setenv("YUNSHU_AUTH_DISABLED", "true")
    from starlette.requests import Request

    from tests.support.engine_stub import loaded_engine, result
    from tests.support.gateway_registry import set_engine
    from yunshu_gateway.main import create_app
    from yunshu_gateway.routers import responses as R  # noqa: N812

    engine = loaded_engine("m")
    seen = {}

    async def gen(*args, **kwargs):
        ev = kwargs["cancel_event"]
        seen["set"] = ev.is_set() and getattr(ev, "explicit_cancel", False)
        return result(text="x")

    engine.generate = gen
    set_engine(engine)
    app = create_app()
    rid = "resp-cancelledbeforeregister01"
    stored_responses.store_response(
        rid, {"id": rid, "object": "response", "status": "cancelled", "output": []}
    )
    request = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/responses",
            "headers": [],
            "query_string": b"",
            "app": app,
            "state": {"_forced_response_id": rid},
            "client": ("127.0.0.1", 1),
            "server": ("t", 80),
            "scheme": "http",
        }
    )
    req = R.ResponsesRequest(model="m", input="hi", max_output_tokens=8)
    asyncio.run(R.create_response(req, request))
    assert seen.get("set") is True
