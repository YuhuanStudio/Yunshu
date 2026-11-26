"""Middleware-level denials (rate limit, auth) speak the protocol family of the endpoint they stop: the
Anthropic error object on /v1/messages, a JSON-RPC 2.0 error on /v1/mcp (a JSON-RPC client cannot parse
{"error": {...}}), the OpenAI envelope elsewhere. Driven through the real middleware in a request."""

from __future__ import annotations

import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.support.api_keys_support import make_app
from yunshu_gateway.middleware.rate_limit import RateLimitMiddleware
from yunshu_gateway.security import key_store


def _limited_client():
    app = FastAPI()

    @app.post("/{path:path}")
    async def ok(path: str):
        return {"ok": True}

    app.add_middleware(RateLimitMiddleware, rpm=1)
    return TestClient(app)


def _second_request(path):
    c = _limited_client()
    assert c.post(path).status_code == 200
    return c.post(path)


def test_rate_limit_on_mcp_is_jsonrpc():
    r = _second_request("/v1/mcp")
    assert r.status_code == 429
    b = r.json()
    assert b["jsonrpc"] == "2.0" and b["id"] is None and b["error"]["code"] == -32600
    assert "Retry-After" in r.headers


def test_rate_limit_on_messages_is_anthropic_shaped():
    r = _second_request("/v1/messages")
    assert r.status_code == 429
    assert (
        r.json()["type"] == "error" and r.json()["error"]["type"] == "rate_limit_error"
    )


def test_rate_limit_on_chat_is_openai_shaped():
    r = _second_request("/v1/chat/completions")
    assert r.status_code == 429
    assert r.json()["error"]["type"] == "rate_limit_error"
    assert r.json()["error"]["code"] == "rate_limit_exceeded"


@pytest.fixture
def secured(tmp_path, monkeypatch):
    monkeypatch.delenv("YUNSHU_AUTH_DISABLED", raising=False)
    monkeypatch.setenv("YUNSHU_AUTH_TOKEN", "tok")
    key_store.configure(tmp_path / "keys.json")
    yield TestClient(make_app())
    key_store._store = None


def test_unauthenticated_mcp_gets_a_jsonrpc_denial(secured):
    r = secured.post("/v1/mcp")
    assert r.status_code == 401
    assert r.json()["jsonrpc"] == "2.0" and r.json()["id"] is None


def test_unauthenticated_messages_is_an_anthropic_authentication_error(secured):
    r = secured.post("/v1/messages")
    assert r.status_code == 401
    assert r.json() == {
        "type": "error",
        "error": {
            "type": "authentication_error",
            "message": r.json()["error"]["message"],
        },
    }


def test_unauthenticated_chat_is_an_openai_invalid_api_key(secured):
    r = secured.post("/v1/chat/completions")
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "invalid_api_key"
    assert r.headers["WWW-Authenticate"] == "Bearer"


@pytest.mark.parametrize(
    "status,kind",
    [
        (401, "authentication_error"),
        (403, "permission_error"),
        (429, "rate_limit_error"),
    ],
)
def test_anthropic_denial_types_follow_the_status(status, kind):
    from types import SimpleNamespace

    from yunshu_gateway.middleware.auth import _ErrorFormatter

    req = SimpleNamespace(url=SimpleNamespace(path="/v1/messages"))
    body = json.loads(_ErrorFormatter.auth_error(req, "no", status).body)
    assert body == {"type": "error", "error": {"type": kind, "message": "no"}}
