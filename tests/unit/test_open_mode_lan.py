"""With no token and no key, a caller from the network is not the local user and may not spend or reach out."""

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from yunshu_gateway.audit import resolve_actor
from yunshu_gateway.middleware.auth import AuthMiddleware
from yunshu_gateway.security import key_store, outward
from yunshu_gateway.server_tools import search


@pytest.fixture(autouse=True)
def _open(tmp_path, monkeypatch):
    for name in ("YUNSHU_AUTH_TOKEN", "YUNSHU_AUTH_DISABLED", "YUNSHU_OPEN_LAN_TOOLS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("YUNSHU_WEB_SEARCH_PROVIDER", "brave")
    monkeypatch.setenv("YUNSHU_BRAVE_API_KEY", "paid")
    store = key_store.configure(tmp_path / "keys.json")
    yield store
    key_store._store = None


def _app():
    app = FastAPI()
    app.add_middleware(AuthMiddleware)

    @app.get("/v1/who")
    async def who(request: Request):
        provider = search.get_provider()
        return {
            "actor": resolve_actor(request),
            "paid": provider is not None,
            "outward": outward.outward_allowed(),
            "forward": outward.forward_headers(),
        }

    return app


def _client(peer: str, host: str):
    return TestClient(_app(), client=(peer, 5000), base_url=f"http://{host}")


LOCAL = ("127.0.0.1", "127.0.0.1")
LAN = ("192.0.2.9", "192.0.2.2")


def test_the_lan_is_someone_else(monkeypatch):
    here = _client(*LOCAL).get("/v1/who").json()
    assert here == {"actor": "owner", "paid": True, "outward": True, "forward": {}}
    there = _client(*LAN).get("/v1/who").json()
    assert there == {
        "actor": "lan",
        "paid": False,
        "outward": False,
        "forward": {outward.HEADER: "1"},
    }
    monkeypatch.setenv("YUNSHU_OPEN_LAN_TOOLS", "1")
    allowed = _client(*LAN).get("/v1/who").json()
    assert allowed["actor"] == "lan" and allowed["paid"] and allowed["outward"]


def test_a_call_made_for_the_lan_stays_the_lans(monkeypatch):
    r = _client(*LOCAL).get("/v1/who", headers={outward.HEADER: "1"}).json()
    assert r["actor"] == "lan" and not r["outward"]


def test_with_a_key_configured_nothing_changes(_open):
    _rec, secret = _open.create("laptop", ["infer"])
    r = (
        _client(*LAN)
        .get("/v1/who", headers={"authorization": f"Bearer {secret}"})
        .json()
    )
    assert r["outward"] and r["paid"] and r["actor"].startswith("key:")
