"""b: the /mcp endpoint must return JSON-RPC 2.0 error objects for malformed
envelopes (it used to take `req: JSONRPCRequest`, so FastAPI rejected bad bodies with
an OpenAI-style HTTP error a JSON-RPC client can't parse). Also: an explicit
`id: null` is a REQUEST, not a notification (only an omitted id is a notification)."""

from __future__ import annotations

import asyncio
import json
import types

import pytest

from tests.support.gateway_registry import registry
from yunshu_gateway.routers import (
    mcp as M,  # noqa: N812  # intentional short module alias
)


class _FakeRequest:
    def __init__(self, raw: bytes | object, headers: dict | None = None):
        self._raw = raw
        self.headers = headers or {}
        self.state = types.SimpleNamespace(rbac_key=None, role="admin")
        self.app = types.SimpleNamespace(
            state=types.SimpleNamespace(registry=registry())
        )

    async def json(self):
        if isinstance(self._raw, (bytes, str)):
            return json.loads(self._raw)  # raises on invalid JSON → PARSE_ERROR
        return self._raw


def _call(raw, monkeypatch, headers=None):
    # _check_permission is imported inside the endpoint from .models — neutralize it.
    monkeypatch.setattr(
        "yunshu_gateway.routers.models._check_permission", lambda *a, **k: None
    )
    resp = asyncio.run(M.mcp_endpoint(_FakeRequest(raw, headers)))
    return resp


def _body(resp):
    return json.loads(bytes(resp.body).decode())


def test_invalid_json_returns_parse_error(monkeypatch):
    resp = _call(b"{not json", monkeypatch)
    b = _body(resp)
    assert b["jsonrpc"] == "2.0"
    assert b["error"]["code"] == -32700  # PARSE_ERROR
    assert b["id"] is None


def test_non_object_body_returns_invalid_request(monkeypatch):
    resp = _call([1, 2, 3], monkeypatch)  # JSON array (batch) not supported
    b = _body(resp)
    assert b["error"]["code"] == -32600  # INVALID_REQUEST
    assert b["id"] is None


def test_missing_method_returns_invalid_request_with_id(monkeypatch):
    resp = _call({"jsonrpc": "2.0", "id": 7}, monkeypatch)  # no `method`
    b = _body(resp)
    assert b["error"]["code"] == -32600
    assert b["id"] == 7  # echoes the request id


def test_missing_method_notification_is_silent(monkeypatch):
    resp = _call({"jsonrpc": "2.0"}, monkeypatch)  # no method, no id → notification
    assert resp.status_code == 202


def test_explicit_id_null_is_a_request_not_notification(monkeypatch):
    # initialize works without an engine; explicit id:null must get a response.
    resp = _call({"jsonrpc": "2.0", "method": "initialize", "id": None}, monkeypatch)
    assert resp.status_code == 200
    b = _body(resp)
    assert "result" in b and b["id"] is None


def test_omitted_id_is_a_notification(monkeypatch):
    resp = _call({"jsonrpc": "2.0", "method": "initialize"}, monkeypatch)
    assert resp.status_code == 202


def test_valid_request_dispatches(monkeypatch):
    resp = _call({"jsonrpc": "2.0", "method": "initialize", "id": 1}, monkeypatch)
    assert resp.status_code == 200
    b = _body(resp)
    assert b["result"]["serverInfo"]["name"] == "yunshu"
    assert b["id"] == 1


_STATELESS = {"mcp-protocol-version": "2026-07-28"}


@pytest.mark.parametrize(
    "raw, code", [(b"{not json", -32700), ([1, 2, 3], -32600), ("42", -32600)]
)
def test_a_stateless_caller_is_told_by_the_status_too(monkeypatch, raw, code):
    """2026-07-28 gives an error code an HTTP status (mcp_protocol.STATELESS_STATUS), so a body that
    never parses is still a 400 and not a 200 carrying an error. The version is read from the
    protocol-version header: the body is the thing that is broken."""
    resp = _call(raw, monkeypatch, headers=_STATELESS)
    assert resp.status_code == 400, f"code {code} came back {resp.status_code}"
    assert _body(resp)["error"]["code"] == code
    # and the body is stamped the way every 2026-07-28 reply is
    assert _body(resp)["id"] is None


@pytest.mark.parametrize("raw, code", [(b"{not json", -32700), ([1, 2, 3], -32600)])
def test_an_older_caller_still_gets_200_with_the_error(monkeypatch, raw, code):
    """The handshake generations answer a JSON-RPC error in a 200 body; only the per-request
    generation puts it in the status."""
    for headers in (None, {"mcp-protocol-version": "2025-11-25"}):
        resp = _call(raw, monkeypatch, headers=headers)
        assert resp.status_code == 200
        assert _body(resp)["error"]["code"] == code


def test_notification_202_carries_no_body(monkeypatch):
    # JSONResponse(None) renders the 4 bytes "null"; a 204 with a body is an HTTP framing
    # violation (uvicorn: "Response content longer than Content-Length") that drops the
    # connection, so the client's next request on it sees "Server disconnected".
    for raw in (
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0"},
        {"jsonrpc": "2.0", "method": "nope/never"},
    ):
        resp = _call(raw, monkeypatch)
        assert resp.status_code == 202
        assert bytes(resp.body) == b""
