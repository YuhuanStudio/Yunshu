"""Shared fixtures for e2e tests."""

import os

import pytest

from tests.support import cpu_only

cpu_only.activate()  # a CPU-only run: the app's shutdown commits to the GPU otherwise


@pytest.fixture(autouse=True)
def _disable_auth(request):
    """Disable auth for all e2e tests by default.

    Auth-related tests manage their own auth env
    and are exempted from the global disable.
    """
    modname = request.module.__name__ if request.module else ""

    is_auth_test = any(kw in modname.lower() for kw in ("auth", "rbac", "middleware"))
    if is_auth_test:
        yield
        return

    old = os.environ.get("YUNSHU_AUTH_DISABLED")
    os.environ["YUNSHU_AUTH_DISABLED"] = "true"
    yield
    if old is None:
        os.environ.pop("YUNSHU_AUTH_DISABLED", None)
    else:
        os.environ["YUNSHU_AUTH_DISABLED"] = old


from tests.support.gateway_registry import gateway_registry  # noqa: E402,F401


@pytest.fixture(autouse=True)
def _gateway_registry(gateway_registry):  # noqa: F811
    """Each test serves from its own EngineRegistry; create_app() returns it."""
    return gateway_registry
