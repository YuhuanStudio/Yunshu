"""Gemini clients present the key as x-goog-api-key or ?key=; the same admission as every route."""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from yunshu_gateway.middleware.auth import AuthMiddleware
from yunshu_gateway.routers import gemini
from yunshu_gateway.security import key_store as api_keys

BODY = {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]}
URL = "/v1beta/models/m:generateContent"


@pytest.fixture(name="store")
def _store(tmp_path, monkeypatch):
    monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("YUNSHU_AUTH_DISABLED", raising=False)
    s = api_keys.configure(tmp_path / "keys.json")
    yield s
    api_keys._store = None


@pytest.fixture(name="client")
def _client(store, monkeypatch):
    store.create("anchor")
    reached: list[str] = []

    async def chat(req, request):
        reached.append(req.model)
        return JSONResponse({"error": {"message": "stop here"}}, status_code=418)

    monkeypatch.setattr(gemini, "create_chat_completion", chat)
    app = FastAPI()
    app.add_middleware(AuthMiddleware)
    app.include_router(gemini.router)
    c = TestClient(app)
    c.reached = reached  # type: ignore[attr-defined]
    return c


def test_header_and_query_key_are_both_accepted(store, client):
    _, sec = store.create("g")
    assert (
        client.post(URL, json=BODY, headers={"x-goog-api-key": sec}).status_code == 418
    )
    assert client.post(f"{URL}?key={sec}", json=BODY).status_code == 418
    assert client.reached == ["m", "m"]


def test_missing_or_wrong_key_is_a_google_401(client):
    for kwargs in ({}, {"headers": {"x-goog-api-key": "ysk-bogus"}}):
        r = client.post(URL, json=BODY, **kwargs)
        assert r.status_code == 401
        assert r.json()["error"]["status"] == "UNAUTHENTICATED"
    assert client.reached == []


def test_revoked_key_and_exhausted_quota_never_reach_the_route(store, client):
    rec, sec = store.create("gone")
    store.delete(rec.id)
    assert (
        client.post(URL, json=BODY, headers={"x-goog-api-key": sec}).status_code == 401
    )
    _, q = store.create("q", quotas={"requests_per_day": 1})
    h = {"x-goog-api-key": q}
    assert client.post(URL, json=BODY, headers=h).status_code == 418
    r = client.post(URL, json=BODY, headers=h)
    assert r.status_code == 429 and r.json()["error"]["status"] == "RESOURCE_EXHAUSTED"
    assert client.reached == ["m"]


def test_the_key_query_parameter_is_only_read_on_gemini_paths(store, client):
    """?key= must not authenticate the other APIs."""
    _, sec = store.create("g")
    app = FastAPI()
    app.add_middleware(AuthMiddleware)

    @app.post("/v1/chat/completions")
    async def chat():
        return {"ok": True}

    assert TestClient(app).post(f"/v1/chat/completions?key={sec}").status_code == 401
