"""A credential header with non-ASCII (or invalid UTF-8) bytes is a clean 401 on every protocol, never a 500.

Covers the static token and a stored key; Authorization, x-api-key and x-goog-api-key, plus the Gemini ``?key=``."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from yunshu_gateway.main import create_app
from yunshu_gateway.security import key_store

ROUTES = {
    "openai": ("/v1/chat/completions", "authorization"),
    "anthropic-bearer": ("/v1/messages", "authorization"),
    "anthropic-key": ("/v1/messages", "x-api-key"),
    "gemini-key": ("/v1beta/models/m:generateContent", "x-goog-api-key"),
    "gemini-bearer": ("/v1beta/models/m:generateContent", "authorization"),
    "ollama": ("/api/chat", "authorization"),
    "responses": ("/v1/responses", "authorization"),
}
VALUES = [
    "é-token".encode("latin-1"),
    "令牌".encode(),
    b"\xff\xfe\x80",
    "ключ".encode(),
]


@pytest.fixture(params=["static-token", "stored-key"])
def client(request, tmp_path, monkeypatch):
    monkeypatch.delenv("YUNSHU_AUTH_DISABLED", raising=False)
    if request.param == "static-token":
        monkeypatch.setenv("YUNSHU_AUTH_TOKEN", "secret-token")
        yield TestClient(create_app(), raise_server_exceptions=False)
    else:
        monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)
        store = key_store.configure(tmp_path / "keys.json")
        store.create("anchor")
        try:
            yield TestClient(create_app(), raise_server_exceptions=False)
        finally:
            key_store._store = None


@pytest.mark.parametrize("route", sorted(ROUTES))
@pytest.mark.parametrize(
    "raw", VALUES, ids=["latin1", "cjk", "invalid-utf8", "cyrillic"]
)
def test_non_ascii_credential_is_401(client, route, raw):
    path, header = ROUTES[route]
    value = b"Bearer " + raw if header == "authorization" else raw
    resp = client.post(
        path,
        content=b"{}",
        headers=[(header.encode(), value), (b"content-type", b"application/json")],
    )
    assert resp.status_code == 401, (route, raw, resp.status_code, resp.text[:200])


@pytest.mark.parametrize("raw", ["令牌", "é", "ключ"])
def test_non_ascii_gemini_query_key_is_401(client, raw):
    resp = client.post("/v1beta/models/m:generateContent", params={"key": raw}, json={})
    assert resp.status_code == 401
