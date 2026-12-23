"""Small API shape errors (B-234: A17, A19)."""

from __future__ import annotations

from tests.support.wire_clients import chunks
from tests.support.wire_harness import Script, install
from yunshu_gateway.wire.errors import anthropic_error


def test_a_bad_request_is_not_a_server_error_on_messages():
    status, body = anthropic_error(ValueError("bad input"))
    assert status == 400 and body["error"]["type"] == "invalid_request_error"
    assert anthropic_error(RuntimeError("x"))[0] == 500


def test_a_responses_stream_that_fails_early_opens_once(monkeypatch):
    client, _ = install(monkeypatch, Script(pieces=chunks("hello", 2), error_after=0))
    raw = client.post(
        "/v1/responses", json={"model": "scripted", "input": "hi", "stream": True}
    ).text
    assert raw.count("event: response.created") == 1, raw
    assert raw.count("event: response.in_progress") == 1
    assert "event: response.failed" in raw
