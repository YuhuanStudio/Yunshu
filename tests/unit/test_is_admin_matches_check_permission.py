"""is_admin and check_permission give the same answer in every auth state (review finding: with no
token and no keys, is_admin trusted the middleware's role stamp, which is on every request, remote
ones of a server bound off loopback included, while check_permission asks local_operator)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from yunshu_gateway.security import key_store as api_keys
from yunshu_gateway.auth_guard import check_permission, is_admin


def _req(host, role="owner", principal=None):
    return SimpleNamespace(
        client=SimpleNamespace(host=host),
        headers={},
        url=SimpleNamespace(hostname="localhost", path="/v1/responses"),
        state=SimpleNamespace(role=role, principal=principal),
    )


@pytest.fixture(autouse=True)
def _no_auth(tmp_path, monkeypatch):
    monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("YUNSHU_AUTH_DISABLED", raising=False)
    api_keys.configure(tmp_path / "keys.json")
    yield
    api_keys._store = None


def _admin_permission(req) -> bool:
    try:
        check_permission(req, "admin")
    except HTTPException:
        return False
    return True


@pytest.mark.parametrize(
    "host,expected",
    [("127.0.0.1", True), ("::1", True), ("192.168.1.20", False), ("8.8.8.8", False)],
)
def test_no_token_no_keys_only_the_local_user_is_admin(host, expected):
    req = _req(host)  # the middleware stamps role=owner on every admitted request
    assert is_admin(req) is expected
    assert is_admin(req) == _admin_permission(req)


def test_a_stored_key_makes_the_stamp_worthless(monkeypatch):
    api_keys.get_store().create("k")
    req = _req("127.0.0.1")
    assert is_admin(req) == _admin_permission(req)


def test_auth_disabled_is_admin_for_everyone(monkeypatch):
    monkeypatch.setenv("YUNSHU_AUTH_DISABLED", "true")
    assert is_admin(_req("8.8.8.8")) is True
    assert _admin_permission(_req("8.8.8.8")) is True


def test_admin_scope_principal_is_admin():
    p = SimpleNamespace(scopes=frozenset({"admin"}))
    q = SimpleNamespace(scopes=frozenset({"infer"}))
    assert is_admin(_req("8.8.8.8", principal=p)) is True
    assert is_admin(_req("8.8.8.8", principal=q)) is False
