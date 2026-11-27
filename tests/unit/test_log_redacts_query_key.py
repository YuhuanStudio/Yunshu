"""A Gemini ``?key=`` credential never reaches a log line (uvicorn access log, audit log, app logs)."""

from __future__ import annotations

import logging

import pytest
from fastapi.testclient import TestClient

from yunshu_gateway import log_redact
from yunshu_gateway.security import key_store as api_keys

SECRET = "ysk-" + "a1b2c3d4" * 6
URL = "/v1beta/models/m:generateContent"
BODY = {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]}


def test_access_log_record_is_masked():
    log_redact.install()
    rec = logging.LogRecord(
        "uvicorn.access",
        logging.INFO,
        __file__,
        1,
        '%s - "%s %s HTTP/%s" %d',
        ("127.0.0.1:1", "POST", f"{URL}?alt=sse&key={SECRET}&x=1", "1.1", 200),
        None,
    )
    for f in logging.getLogger("uvicorn.access").filters:
        f.filter(rec)
    out = rec.getMessage()
    assert SECRET not in out and "key=[redacted]&x=1" in out and "alt=sse" in out


def test_install_is_idempotent():
    log_redact.install()
    log_redact.install()
    filters = logging.getLogger("uvicorn.access").filters
    assert sum(isinstance(f, log_redact.RedactQueryKeys) for f in filters) == 1


@pytest.mark.parametrize("good", [True, False])
def test_no_log_record_of_a_request_carries_the_key(
    tmp_path, monkeypatch, caplog, good
):
    monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("YUNSHU_AUTH_DISABLED", raising=False)
    store = api_keys.configure(tmp_path / "keys.json")
    try:
        _, sec = store.create("g")
        key = sec if good else SECRET
        from yunshu_gateway.main import create_app

        caplog.set_level(logging.DEBUG)
        with TestClient(create_app(), raise_server_exceptions=False) as client:
            client.post(f"{URL}?key={key}", json=BODY)
        # the test client's own httpx line is the caller's log, not the server's
        server = [r for r in caplog.records if not r.name.startswith("httpx")]
        assert server and all(key not in r.getMessage() for r in server)
    finally:
        api_keys._store = None


def test_websocket_token_query_is_masked():
    """``?token=`` is a credential carrier for browser WebSockets (``ws_credential``); uvicorn logs the whole target."""
    log_redact.install()
    rec = logging.LogRecord(
        "uvicorn.error",
        logging.INFO,
        __file__,
        1,
        '%s - "WebSocket %s" [accepted]',
        ("127.0.0.1:1", f"/v1/stream?max_tokens=5&token={SECRET}"),
        None,
    )
    for f in logging.getLogger("uvicorn.error").filters:
        f.filter(rec)
    out = rec.getMessage()
    assert SECRET not in out and "token=[redacted]" in out and "max_tokens=5" in out
