"""RateLimitMiddleware is pure ASGI: it limits per client, refunds on 401/403 and passes streamed chunks untouched."""

from __future__ import annotations

import asyncio

from yunshu_gateway.middleware.rate_limit import RateLimitMiddleware


def _scope(path="/v1/chat/completions", method="POST", client="1.2.3.4"):
    return {
        "type": "http",
        "method": method,
        "path": path,
        "headers": [],
        "client": (client, 5000),
    }


def _call(mw, scope):
    sent = []

    async def send(m):
        sent.append(m)

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    asyncio.run(mw(scope, receive, send))
    return sent


def _app(status):
    async def app(scope, receive, send):
        await send({"type": "http.response.start", "status": status, "headers": []})
        await send({"type": "http.response.body", "body": b"a", "more_body": True})
        await send({"type": "http.response.body", "body": b"b", "more_body": False})

    return app


def test_over_limit_gets_429_and_chunks_pass_untouched():
    mw = RateLimitMiddleware(_app(200), rpm=2)
    for _ in range(2):
        out = _call(mw, _scope())
        assert [m.get("body") for m in out[1:]] == [b"a", b"b"]
    out = _call(mw, _scope())
    assert out[0]["status"] == 429


def test_auth_failures_are_refunded():
    mw = RateLimitMiddleware(_app(401), rpm=2)
    for _ in range(10):
        assert _call(mw, _scope())[0]["status"] == 401  # never exhausts the bucket


def test_public_paths_and_preflight_are_not_limited():
    mw = RateLimitMiddleware(_app(200), rpm=1)
    for _ in range(5):
        assert _call(mw, _scope("/health", "GET"))[0]["status"] == 200
        assert _call(mw, _scope(method="OPTIONS"))[0]["status"] == 200


def test_other_clients_have_their_own_bucket():
    mw = RateLimitMiddleware(_app(200), rpm=1)
    assert _call(mw, _scope(client="9.9.9.9"))[0]["status"] == 200
    assert _call(mw, _scope(client="9.9.9.9"))[0]["status"] == 429
    assert _call(mw, _scope(client="8.8.8.8"))[0]["status"] == 200
