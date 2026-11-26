"""/api/chat and /api/generate run the chat route in-process: the caller's key is admitted once,
by the same middleware and the same permission check as /v1/chat/completions, and a refusal there
is a refusal here (no loopback socket to lend an internal credential)."""

from __future__ import annotations

import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.support.gateway_registry import registry
from tests.support.api_keys_support import H
from yunshu_gateway.auth_guard import check_permission
from yunshu_gateway.middleware.auth import AuthMiddleware
from yunshu_gateway.middleware.live_cors import LiveCORSMiddleware
from yunshu_gateway.routers import ollama
from yunshu_gateway.security import key_store as api_keys

BODY = {"model": "m", "stream": False, "messages": [{"role": "user", "content": "hi"}]}


@pytest.fixture(name="store")
def _store(tmp_path, monkeypatch):
    monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("YUNSHU_AUTH_DISABLED", raising=False)
    s = api_keys.configure(tmp_path / "keys.json")
    yield s
    api_keys._store = None


@pytest.fixture(name="client")
def _client(store, monkeypatch):
    store.create("anchor")  # with no stored key at all the server is open: keep auth on
    calls: list[str] = []

    async def chat(req, request):
        # the real route's first act, so the scope check is the one /v1/chat/completions makes
        check_permission(request, "can_infer")
        calls.append(req.model)
        from tests.support.stream_scenarios import _Engine, _o
        from yunshu_gateway.routers import chat as chat_mod

        monkeypatch.setattr(chat_mod, "_record_metrics", lambda *a, **k: None)
        return chat_mod._open_chat_stream(
            _Engine(
                [
                    _o("ok", n=1, prompt_tokens=1),
                    _o("", n=1, finish="stop", prompt_tokens=1),
                ]
            ),
            [],
            req,
            "chatcmpl-0123456789abcdef",
        )

    monkeypatch.setattr(ollama, "chat_round", chat)
    app = FastAPI()
    app.state.registry = registry()
    app.add_middleware(AuthMiddleware)
    app.add_middleware(LiveCORSMiddleware)
    app.include_router(ollama.router)
    c = TestClient(app)
    c.calls = calls  # type: ignore[attr-defined]
    return c


def test_valid_key_reaches_the_route(store, client):
    _, sec = store.create("ok")
    r = client.post("/api/chat", json=BODY, headers=H(sec))
    assert r.status_code == 200 and r.json()["message"]["content"] == "ok"
    assert client.calls == ["m"]


def test_revoked_key_is_refused_before_the_route(store, client):
    rec, sec = store.create("gone")
    store.delete(rec.id)
    assert client.post("/api/chat", json=BODY, headers=H(sec)).status_code == 401
    assert (
        client.post(
            "/api/generate", json={**BODY, "prompt": "p"}, headers=H(sec)
        ).status_code
        == 401
    )
    assert client.calls == []


def test_disabled_key_is_refused(store, client):
    rec, sec = store.create("off")
    store.update(rec.id, {"enabled": False})
    assert client.post("/api/chat", json=BODY, headers=H(sec)).status_code == 401
    assert client.calls == []


def test_exhausted_quota_is_a_429_and_never_generates(store, client):
    _, sec = store.create("q", quotas={"requests_per_day": 1})
    assert client.post("/api/chat", json=BODY, headers=H(sec)).status_code == 200
    r = client.post("/api/chat", json=BODY, headers=H(sec))
    assert r.status_code == 429
    assert client.calls == ["m"]


def test_no_key_is_refused_once_keys_exist(store, client):
    assert client.post("/api/chat", json=BODY).status_code == 401
    assert (
        client.post("/api/chat", json=BODY, headers=H("ysk-bogus")).status_code == 401
    )
    assert client.calls == []


def test_one_request_takes_one_concurrency_slot(store, client):
    """The old loopback needed an internal header so a max_concurrent=1 key did not 429 itself;
    in-process there is no second admission at all."""
    _, sec = store.create("c", quotas={"max_concurrent": 1})
    assert client.post("/api/chat", json=BODY, headers=H(sec)).status_code == 200
    assert client.post("/api/chat", json=BODY, headers=H(sec)).status_code == 200


def test_cors_preflight_needs_no_key(store, client, monkeypatch):
    monkeypatch.setenv("YUNSHU_CORS_ORIGINS", "http://app.example")
    r = client.options(
        "/api/chat",
        headers={
            "Origin": "http://app.example",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "authorization,content-type",
        },
    )
    assert r.status_code == 200
    assert r.headers["access-control-allow-origin"] == "http://app.example"
    assert json.dumps(client.calls) == "[]"
