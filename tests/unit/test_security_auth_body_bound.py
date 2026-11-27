"""The auth layer runs before the request-size guard, so its own body read must be bounded.

Tavily clients may carry the key in the JSON body (``api_key``). Reading that body for an unauthenticated
caller used to buffer it whole, however large, before any limit applied.
"""

from __future__ import annotations

import asyncio

import pytest

from yunshu_gateway.middleware.auth import AuthMiddleware


async def _run(app, path: str, chunks: int, chunk: bytes):
    consumed = 0
    sent = 0
    status = None

    async def receive():
        nonlocal consumed, sent
        if sent < chunks:
            sent += 1
            consumed += len(chunk)
            return {"type": "http.request", "body": chunk, "more_body": sent < chunks}
        await asyncio.sleep(0)
        return {"type": "http.disconnect"}

    async def send(message):
        nonlocal status
        if message["type"] == "http.response.start":
            status = message["status"]

    scope = {
        "type": "http",
        "method": "POST",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "headers": [(b"host", b"localhost"), (b"content-type", b"application/json")],
        "client": ("203.0.113.9", 5555),
        "server": ("127.0.0.1", 8000),
        "scheme": "http",
        "http_version": "1.1",
        "state": {},
    }
    await app(scope, receive, send)
    return status, consumed


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("YUNSHU_AUTH_TOKEN", "tok")
    monkeypatch.delenv("YUNSHU_AUTH_DISABLED", raising=False)


async def _never(scope, receive, send):  # pragma: no cover - must not be reached
    raise AssertionError("an unauthenticated request reached the app")


@pytest.mark.asyncio
async def test_unauthenticated_tavily_body_is_read_only_up_to_a_small_bound():
    status, consumed = await _run(
        AuthMiddleware(_never), "/tavily/search", 4096, b"x" * 65536
    )  # a 256 MiB stream
    assert status == 401
    assert consumed <= 2 * 1024 * 1024


@pytest.mark.asyncio
async def test_a_body_borne_tavily_key_still_authenticates_and_the_route_sees_the_body():
    import json

    seen = {}

    async def app(scope, receive, send):
        msg = await receive()
        seen["body"] = msg["body"]
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"{}"})

    payload = json.dumps({"api_key": "tok", "query": "q"}).encode()
    status, _ = await _run(AuthMiddleware(app), "/tavily/search", 1, payload)
    assert status == 200
    assert seen["body"] == payload
