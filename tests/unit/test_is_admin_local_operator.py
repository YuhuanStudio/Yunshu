"""is_admin with no token and no stored keys: the owner stamp AND a local operator, judged from the real request headers.

A direct loopback peer is the person at the machine; a proxy hop, a forwarded-for chain with a foreign address, a foreign or
null Origin, or a non-loopback Host (DNS rebinding) is not, whatever role the middleware stamped."""

from __future__ import annotations

import pytest
from fastapi import HTTPException
from starlette.requests import Request

from yunshu_gateway.auth_guard import check_permission, is_admin
from yunshu_gateway.security import key_store as api_keys


def _req(*, host="127.0.0.1", role="owner", headers=None):
    raw = [(k.lower().encode(), v.encode()) for k, v in (headers or {}).items()]
    req = Request(
        {
            "type": "http",
            "method": "GET",
            "path": "/v1/files",
            "headers": raw,
            "query_string": b"",
            "client": (host, 5000),
            "scheme": "http",
            "server": ("127.0.0.1", 8000),
        }
    )
    req.state.role = role
    return req


@pytest.fixture(autouse=True)
def _no_auth(tmp_path, monkeypatch):
    monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("YUNSHU_AUTH_DISABLED", raising=False)
    api_keys.configure(tmp_path / "keys.json")
    yield
    api_keys._store = None


def _permitted(req) -> bool:
    try:
        check_permission(req, "admin")
    except HTTPException:
        return False
    return True


LOCAL = {"host": "localhost:8000"}


@pytest.mark.parametrize(
    ("kw", "expected"),
    [
        ({"headers": LOCAL}, True),  # local, stamped owner
        ({"headers": LOCAL, "role": ""}, False),  # local, no stamp
        ({"headers": LOCAL, "role": "viewer"}, False),
        ({"headers": LOCAL, "role": "admin"}, True),
        ({"headers": LOCAL, "role": "system"}, True),
        ({"host": "10.0.0.5", "headers": LOCAL}, False),  # remote peer, stamped owner
        ({"host": "10.0.0.5", "role": ""}, False),
        # a proxy on this machine forwarding a remote browser
        ({"headers": {**LOCAL, "x-forwarded-for": "203.0.113.9"}}, False),
        ({"headers": {**LOCAL, "x-forwarded-for": "127.0.0.1, 203.0.113.9"}}, False),
        ({"headers": {**LOCAL, "x-forwarded-for": "127.0.0.1, ::1"}}, True),
        ({"headers": {**LOCAL, "x-real-ip": "203.0.113.9"}}, False),
        ({"headers": {**LOCAL, "forwarded": "for=203.0.113.9"}}, False),
        # a page on another site, or a DNS-rebound name, reaching the loopback socket
        ({"headers": {"host": "evil.example:8000"}}, False),
        ({"headers": {**LOCAL, "origin": "https://evil.example"}}, False),
        ({"headers": {**LOCAL, "origin": "null"}}, False),
        ({"headers": {**LOCAL, "origin": "http://localhost:5173"}}, True),
    ],
)
def test_the_owner_stamp_counts_only_for_a_local_operator(kw, expected):
    req = _req(**kw)
    assert is_admin(req) is expected
    if (
        req.state.role == "owner"
    ):  # the middleware stamps owner on every admitted request: then both rules agree
        assert is_admin(req) == _permitted(req)


def test_a_stored_key_ends_the_local_rule():
    api_keys.get_store().create("k")
    assert is_admin(_req(headers=LOCAL)) is False
