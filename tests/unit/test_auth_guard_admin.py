"""One admin rule for ownership decisions (stored responses, files, containers, batches, cancel).

Before the merge, the Responses-side rule fell back to the legacy ``role="owner"`` stamp when a request had no principal,
which the auth middleware puts on every admitted request (infer-only keys included); the cancel-side rule did not.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from yunshu_gateway import auth_guard
from yunshu_gateway.security import key_store


def _req(principal=None, role="", host="8.8.8.8"):
    from starlette.requests import Request

    req = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/responses",
            "headers": [],
            "query_string": b"",
            "client": (host, 1),
            "scheme": "http",
            "server": ("example.com", 80),
        }
    )
    req.state.role = role
    if principal is not None:
        req.state.principal = principal
    return req


def _scopes(*s):
    return SimpleNamespace(scopes=set(s))


@pytest.fixture
def cfg(monkeypatch):
    def _set(disabled=False, token="", has_keys=False):
        monkeypatch.setattr(
            auth_guard.settings,
            "get_bool",
            lambda k, *a: disabled if k == "YUNSHU_AUTH_DISABLED" else False,
        )
        monkeypatch.setattr(
            auth_guard.settings,
            "get",
            lambda k, *a: token if k == "YUNSHU_AUTH_TOKEN" else None,
        )
        monkeypatch.setattr(
            key_store,
            "get_store",
            lambda: SimpleNamespace(has_keys=lambda: has_keys, locked=lambda: False),
        )

    return _set


def test_auth_disabled_and_unconfigured_local_owner_are_admin(cfg):
    cfg(disabled=True)
    assert auth_guard.is_admin(_req())
    cfg()
    # with no token and no keys the one local user is the admin; a remote caller is not, whatever
    # the middleware stamped (check_permission asks the same question: local_operator)
    assert auth_guard.is_admin(_req(role="owner", host="127.0.0.1"))
    assert not auth_guard.is_admin(_req(role="owner", host="8.8.8.8"))


def test_with_keys_configured_the_owner_role_stamp_grants_nothing(cfg):
    cfg(has_keys=True)
    # no principal, only the legacy stamp: not admin (the Responses-side rule said yes)
    assert not auth_guard.is_admin(_req(role="owner"))
