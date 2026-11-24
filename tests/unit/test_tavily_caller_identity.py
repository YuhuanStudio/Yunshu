"""T16: the Tavily in-process inference runs under the calling request's key, not the owner token."""

import asyncio
import contextlib
from types import SimpleNamespace

from fastapi import FastAPI, Request

from tests.support.gateway_registry import registry
from yunshu_engine import settings
from yunshu_gateway.routers import tavily


def _app(seen: list[str], internal: list[str]) -> FastAPI:
    app = FastAPI()
    app.state.registry = registry()

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        seen.append(request.headers.get("authorization", ""))
        internal.append(request.headers.get("x-yunshu-internal", ""))
        return {"choices": [{"message": {"content": "ok"}}]}

    return app


def test_generator_uses_the_callers_key(monkeypatch) -> None:

    monkeypatch.setattr(registry(), "display_model_id", "m")
    monkeypatch.setattr(registry(), "engine", None)
    monkeypatch.setattr(
        settings,
        "get",
        lambda name, *a, **k: "owner-token" if name == "YUNSHU_AUTH_TOKEN" else None,
    )
    seen: list[str] = []
    internal: list[str] = []
    app = _app(seen, internal)
    request = SimpleNamespace(app=app, headers={})

    async def go() -> None:
        generate = tavily.service(request).generator
        # the request body of /tavily/feedback never reaches a model; execute only has to bind the caller
        fake = SimpleNamespace(
            headers={"authorization": "Bearer key-A"},
            app=app,
            url=SimpleNamespace(path="/tavily/feedback"),
        )
        with contextlib.suppress(Exception):
            await tavily.execute("feedback", {"request_id": "x", "rating": 1}, fake)
        await generate("s", "u", None, 8)
        tavily._caller_auth.set(None)
        await generate("s", "u", None, 8)

    asyncio.run(go())
    assert seen == ["Bearer key-A", "Bearer owner-token"]
    # the caller's key rides with the internal marker (its concurrency slot is held by the outer request)
    from yunshu_gateway.security.principal import INTERNAL_SECRET

    assert internal == [INTERNAL_SECRET, ""]
