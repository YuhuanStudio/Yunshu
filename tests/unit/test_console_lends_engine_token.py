"""The person at this Mac can use the Playground on a keyed engine without typing a key.

12-14: stored API keys switch engine auth on, and inference stays key-gated even for a loopback caller, so every
Playground send through the console answered 401 "Check the access token". The console now lends its own engine
credential to a credential-less local operator, and to nobody else.
"""

from __future__ import annotations

import httpx
import pytest
from fastapi import FastAPI, Request

from yunshu_console.app import create_app as console_app


def _chain(
    browser_peer: str, engine_token: str | None = "console-tok"
) -> httpx.AsyncClient:
    engine = FastAPI()

    @engine.post("/v1/chat/completions")
    async def echo(request: Request):
        return {"auth": request.headers.get("authorization")}

    upstream = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=engine, client=("127.0.0.1", 4000)),
        base_url="http://127.0.0.1:8000",
        timeout=5,
    )
    console = console_app(
        "http://127.0.0.1:8000", client=upstream, poll=False, engine_token=engine_token
    )
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=console, client=(browser_peer, 5555)),
        base_url="http://127.0.0.1:8100",
    )


@pytest.mark.asyncio
async def test_local_operator_without_a_key_gets_the_console_credential():
    async with _chain("127.0.0.1") as c:
        r = await c.post("/v1/chat/completions", json={})
    assert r.json()["auth"] == "Bearer console-tok"


@pytest.mark.asyncio
async def test_a_presented_key_is_never_replaced():
    async with _chain("127.0.0.1") as c:
        r = await c.post(
            "/v1/chat/completions", json={}, headers={"authorization": "Bearer own"}
        )
        x = await c.post("/v1/chat/completions", json={}, headers={"x-api-key": "own"})
    assert r.json()["auth"] == "Bearer own"
    assert x.json()["auth"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "peer,headers",
    [
        ("192.168.1.50", {}),  # a LAN browser
        ("192.168.1.50", {"x-forwarded-for": "127.0.0.1"}),  # forging loopback
        (
            "127.0.0.1",
            {"x-forwarded-for": "203.0.113.9"},
        ),  # a proxy in front of the console
        ("127.0.0.1", {"origin": "https://evil.example"}),  # another site's page
    ],
)
async def test_nobody_else_borrows_it(peer, headers):
    async with _chain(peer) as c:
        r = await c.post("/v1/chat/completions", json={}, headers=headers)
    # the engine sees no credential, or the console refuses the request itself (a cross-site page)
    assert r.status_code != 200 or r.json()["auth"] is None


@pytest.mark.asyncio
async def test_no_console_credential_changes_nothing():
    async with _chain("127.0.0.1", engine_token=None) as c:
        r = await c.post("/v1/chat/completions", json={})
    assert r.json()["auth"] is None
