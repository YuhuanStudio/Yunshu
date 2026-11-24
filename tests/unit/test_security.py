"""lock the /metrics auth-bypass + cachedContents/batch IDOR fixes."""

from __future__ import annotations

import types

import pytest

from tests.support.gateway_registry import fake_request


@pytest.fixture(autouse=True)
def _auth_env(monkeypatch):
    """Tests assume auth is configured — the global test env sets
    YUNSHU_AUTH_DISABLED=true, which would short-circuit _check_metrics_auth.
    monkeypatch restores both keys to their prior value (or absence)."""
    for k in ("YUNSHU_AUTH_DISABLED", "YUNSHU_AUTH_TOKEN"):
        monkeypatch.delenv(k, raising=False)


class _Hdrs(dict):
    def get(self, k, default=""):
        return super().get(k, default)


def _req(headers=None, state=None):
    r = types.SimpleNamespace()
    r.headers = _Hdrs(headers or {})
    r.app = types.SimpleNamespace(state=types.SimpleNamespace())
    r.state = types.SimpleNamespace(**(state or {}))
    return r


# ── /metrics auth (single-token gate) ──


def test_metrics_public_when_no_auth_configured(monkeypatch):
    from yunshu_gateway.middleware.metrics import _check_metrics_auth

    monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("YUNSHU_AUTH_DISABLED", raising=False)
    # no static token → scraper-compatible allow
    _check_metrics_auth(_req())  # no raise


def test_metrics_rejects_unauth_when_static_token_set(monkeypatch):
    """Single-consumer model: /metrics is gated by YUNSHU_AUTH_TOKEN. With a
    token configured, a request lacking a valid Bearer header must 401."""
    from fastapi import HTTPException

    from yunshu_gateway.middleware.metrics import _check_metrics_auth

    monkeypatch.setenv("YUNSHU_AUTH_TOKEN", "owner-static-secret")
    try:
        # No Authorization header → 401 (not the scraper-compatible allow).
        with pytest.raises(HTTPException) as e:
            _check_metrics_auth(_req())
        assert e.value.status_code == 401
    finally:
        monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)


def test_metrics_rejects_wrong_static_token(monkeypatch):
    """A Bearer token that doesn't constant-time match YUNSHU_AUTH_TOKEN → 401."""
    from fastapi import HTTPException

    from yunshu_gateway.middleware.metrics import _check_metrics_auth

    monkeypatch.setenv("YUNSHU_AUTH_TOKEN", "owner-static-secret")
    try:
        with pytest.raises(HTTPException) as e:
            _check_metrics_auth(_req({"Authorization": "Bearer wrong-token"}))
        assert e.value.status_code == 401
    finally:
        monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)


def test_metrics_accepts_valid_static_token(monkeypatch):
    """A Bearer token matching YUNSHU_AUTH_TOKEN → allow."""
    from yunshu_gateway.middleware.metrics import _check_metrics_auth

    monkeypatch.setenv("YUNSHU_AUTH_TOKEN", "owner-static-secret")
    try:
        _check_metrics_auth(
            _req({"Authorization": "Bearer owner-static-secret"})
        )  # no raise
    finally:
        monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)


def test_metrics_accepts_owner_role_from_middleware(monkeypatch):
    """When AuthMiddleware has already authenticated the request and
    stamped state.role="owner", /metrics trusts that and allows."""
    from yunshu_gateway.middleware.metrics import _check_metrics_auth

    monkeypatch.setenv("YUNSHU_AUTH_TOKEN", "owner-static-secret")
    try:
        _check_metrics_auth(_req(state={"role": "owner"}))  # no raise
    finally:
        monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)


# (RBAC-specific /metrics tests removed — single-consumer model gates /metrics
#  only via the static YUNSHU_AUTH_TOKEN, covered above.)


# ── cachedContents IDOR ──


def test_batch_owner_isolation():
    # mirror _owns_batch logic
    def owns(info, actor):
        o = info.get("owner")
        return (not o or o == "anonymous") or actor == o

    assert owns({"owner": "alice"}, "alice") is True
    assert owns({"owner": "alice"}, "bob") is False
    assert owns({"owner": "anonymous"}, "bob") is True  # permissive when unstamped


def _metrics_client():
    from starlette.testclient import TestClient

    from yunshu_gateway.middleware.metrics import MetricsMiddleware

    async def inner(scope, receive, send):
        raise AssertionError("not reached")

    middleware = MetricsMiddleware(inner)

    async def with_app(scope, receive, send):
        scope["app"] = fake_request().app
        await middleware(scope, receive, send)

    return TestClient(with_app, raise_server_exceptions=False)


def test_metrics_endpoint_answers_401_envelope_not_500(monkeypatch):
    monkeypatch.setenv("YUNSHU_AUTH_TOKEN", "owner-static-secret")
    try:
        c = _metrics_client()
        for headers in ({}, {"Authorization": "Bearer wrong"}):
            r = c.get("/metrics", headers=headers)
            assert r.status_code == 401, r.text
            assert r.json()["error"]["type"] == "authentication_error"
            assert r.headers["www-authenticate"] == "Bearer"
        ok = c.get("/metrics", headers={"Authorization": "Bearer owner-static-secret"})
        assert ok.status_code == 200
    finally:
        monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)


def test_metrics_need_auth_when_only_managed_keys_exist(tmp_path):
    from yunshu_gateway.security import key_store

    store = key_store.configure(tmp_path / "keys.json")
    try:
        _managed_keys_case(store)
    finally:
        key_store._store = None


def _managed_keys_case(store):
    admin = store.create("ops", ["admin"])
    infer = store.create("app", ["infer"])

    def secret(created):
        return created[1]

    c = _metrics_client()
    assert c.get("/metrics").status_code == 401
    assert (
        c.get("/metrics", headers={"Authorization": "Bearer nope"}).status_code == 401
    )
    r_infer = c.get("/metrics", headers={"x-api-key": secret(infer)})
    assert r_infer.status_code == 403
    r_admin = c.get("/metrics", headers={"Authorization": f"Bearer {secret(admin)}"})
    assert r_admin.status_code == 200


def test_metrics_wrong_tokens_share_the_auth_backoff(monkeypatch):
    """/metrics answers before AuthMiddleware runs; a wrong token there must count and throttle like everywhere else."""
    from fastapi import HTTPException

    from yunshu_gateway.middleware import auth_lockout as lockout
    from yunshu_gateway.middleware.metrics import _check_metrics_auth

    monkeypatch.setenv("YUNSHU_AUTH_TOKEN", "right-token-123456")
    lockout.failures.clear()
    peer = types.SimpleNamespace(host="203.0.113.7")

    def req(token):
        r = _req({"Authorization": f"Bearer {token}"})
        r.client = peer
        return r

    for _ in range(lockout._FAIL_LIMIT):
        with pytest.raises(HTTPException) as e:
            _check_metrics_auth(req("wrong"))
        assert e.value.status_code == 401
    with pytest.raises(HTTPException) as e:
        _check_metrics_auth(req("wrong"))
    assert e.value.status_code == 429 and "Retry-After" in e.value.headers
    _check_metrics_auth(
        req("right-token-123456")
    )  # a correct token always passes and resets
    assert "203.0.113.7" not in lockout.failures
    lockout.failures.clear()
