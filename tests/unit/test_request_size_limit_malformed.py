"""R16: request_size_limit must reject a malformed Content-Length, not fail open."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from yunshu_gateway.main import create_app


@pytest.mark.parametrize("value", ["abc", "-5", "1e3", "12 34", ""])
def test_malformed_content_length_rejected(value):
    app = create_app()
    with TestClient(app) as client:
        resp = client.post(
            "/v1/chat/completions",
            content=b"{}",
            headers={"content-length": value, "content-type": "application/json"},
        )
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "invalid_content_length"


def test_malformed_content_length_anthropic_shape():
    app = create_app()
    with TestClient(app) as client:
        resp = client.post(
            "/v1/messages",
            content=b"{}",
            headers={"content-length": "abc", "content-type": "application/json"},
        )
    assert resp.status_code == 400
    assert resp.json()["type"] == "error"


def test_valid_content_length_unaffected():
    app = create_app()
    with TestClient(app) as client:
        resp = client.get("/health")
    assert resp.status_code == 200, resp.text


# One generation route per protocol: its refusal for an oversized body and a bad Content-Length
# is typed in that protocol's own error shape, never a bare status or an HTML page.
_PATHS = {
    "openai": "/v1/chat/completions",
    "completions": "/v1/completions",
    "responses": "/v1/responses",
    "embeddings": "/v1/embeddings",
    "anthropic": "/v1/messages",
    "gemini": "/v1beta/models/m:generateContent",
    "ollama": "/api/chat",
}


def _message(body: dict) -> str:
    err = body["error"]
    return err if isinstance(err, str) else err["message"]


@pytest.mark.parametrize("proto", sorted(_PATHS))
def test_oversized_body_is_typed_413_on_every_protocol(monkeypatch, proto):
    monkeypatch.setenv("YUNSHU_MAX_REQUEST_SIZE", "200")
    with TestClient(create_app()) as client:
        resp = client.post(
            _PATHS[proto],
            content=b"x" * 500,
            headers={"content-type": "application/json"},
        )
    assert resp.status_code == 413
    body = resp.json()
    assert "too large" in _message(body)
    if proto == "anthropic":
        assert body["type"] == "error"
    elif proto == "gemini":
        assert body["error"]["code"] == 413 and body["error"]["status"]
    elif proto == "ollama":
        assert isinstance(body["error"], str)
    else:
        assert body["error"]["code"] == "request_too_large"


@pytest.mark.parametrize("proto", sorted(_PATHS))
def test_chunked_oversized_body_is_413_on_every_protocol(monkeypatch, proto):
    """No Content-Length: the stream is byte-counted, same typed refusal."""
    monkeypatch.setenv("YUNSHU_MAX_REQUEST_SIZE", "200")

    def chunks():
        yield b"x" * 150
        yield b"x" * 150

    with TestClient(create_app()) as client:
        resp = client.post(
            _PATHS[proto],
            content=chunks(),
            headers={"content-type": "application/json"},
        )
    assert resp.status_code == 413
    assert "too large" in _message(resp.json())


@pytest.mark.parametrize("proto", sorted(_PATHS))
def test_bad_content_length_is_typed_400_on_every_protocol(proto):
    with TestClient(create_app()) as client:
        resp = client.post(
            _PATHS[proto],
            content=b"{}",
            headers={"content-length": "abc", "content-type": "application/json"},
        )
    assert resp.status_code == 400
    assert "Content-Length" in _message(resp.json())


@pytest.mark.parametrize("proto", sorted(_PATHS))
@pytest.mark.parametrize("raw", [b"{not json", b"[1, 2]", b"\xff\xfe\x00", b""])
def test_malformed_body_is_typed_400_on_every_protocol(proto, raw):
    with TestClient(create_app()) as client:
        resp = client.post(
            _PATHS[proto], content=raw, headers={"content-type": "application/json"}
        )
    assert resp.status_code in (400, 422)
    body = resp.json()
    assert _message(body)  # a typed error with a message, in every dialect
