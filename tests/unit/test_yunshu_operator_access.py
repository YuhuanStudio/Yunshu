"""Who reaches the operator routes on a server nobody configured auth for.

The router package's docstring used to say its access "follows the inference endpoints": open on a
default local server. It does not. Inference is open to anyone who can reach the port; the operator
reads (memory, host, history) ask for ``can_manage_models``, and with no auth configured
``check_permission`` answers that only for a caller from this machine — a remote one gets a 401
that says to set a token. The two halves are pinned here so the docstring cannot drift back.
"""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.support.gateway_registry import registry
from yunshu_gateway.middleware.auth import AuthMiddleware
from yunshu_gateway.routers.yunshu import status
from yunshu_gateway.security import key_store

# can_manage_models reads: what the console's machine pages show.
OPERATOR_READS = ("/v1/yunshu/memory", "/v1/yunshu/host", "/v1/yunshu/history")
REMOTE = ("192.0.2.9", 5000)
LOCAL = ("127.0.0.1", 5000)


@pytest.fixture
def app_for(tmp_path, monkeypatch):
    monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("YUNSHU_AUTH_DISABLED", raising=False)
    key_store.configure(tmp_path / "keys.json")  # no keys in it
    app = FastAPI()
    app.state.registry = registry()
    app.add_middleware(AuthMiddleware)
    app.include_router(status.router, prefix="/v1")
    yield app
    key_store._store = None


def _client(app, peer):
    return TestClient(app, client=peer, base_url="http://127.0.0.1")


def test_inference_reads_are_open_to_anyone_who_reaches_the_port(app_for):
    assert _client(app_for, REMOTE).get("/v1/yunshu/status").status_code == 200
    assert _client(app_for, LOCAL).get("/v1/yunshu/status").status_code == 200


def test_the_operator_reads_are_this_machine_only(app_for):
    remote = _client(app_for, REMOTE)
    for path in OPERATOR_READS:
        refused = remote.get(path)
        assert refused.status_code == 401, path
        assert "YUNSHU_AUTH_TOKEN" in refused.text, path
    local = _client(app_for, LOCAL)
    for path in OPERATOR_READS:
        assert local.get(path).status_code == 200, path


def test_a_download_is_followed_under_the_same_rule_on_both_paths(app_for):
    """LM Studio's path reads the same job as our own, so it asks for the same right."""
    from yunshu_gateway.routers import admin_models, lmstudio

    app_for.include_router(admin_models.router, prefix="/v1")
    app_for.include_router(lmstudio.router)
    paths = ("/v1/yunshu/downloads/none", "/api/v1/models/download/status/none")
    for path in paths:
        assert _client(app_for, REMOTE).get(path).status_code == 401, path
        assert _client(app_for, LOCAL).get(path).status_code == 404, path
