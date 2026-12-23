"""A write that counts only because it comes from this Mac must come from a page of the address it writes to: a web
app on another local port is not the person here. Native programs and the console itself keep working."""

import socket

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from yunshu_console import app as console
from yunshu_gateway import local_operator as lo
from yunshu_gateway.auth_guard import check_permission
from yunshu_gateway.middleware.auth import AuthMiddleware
from yunshu_gateway.net import loopback
from yunshu_gateway.routers import admin_settings
from yunshu_gateway.security import key_store

LAN = "192.0.2.2"  # this Mac's own address in these tests
NAME = socket.gethostname()


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("YUNSHU_HOME", str(tmp_path / "state"))
    for name in ("YUNSHU_AUTH_TOKEN", "YUNSHU_AUTH_DISABLED", "YUNSHU_CONFIG"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(loopback, "is_own_address", lambda h: h == LAN)
    monkeypatch.setattr(console, "_KEYS", None)
    key_store._store = None
    yield
    key_store._store = None


def _engine() -> FastAPI:
    app = FastAPI()
    app.add_middleware(AuthMiddleware)
    app.include_router(admin_settings.router, prefix="/v1")

    @app.post("/v1/models/load")
    async def load(request: Request):
        check_permission(request, "can_load_models")
        return {}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        check_permission(request, "can_infer")
        return {}

    return app


def _client(host="127.0.0.1", peer="127.0.0.1"):
    return TestClient(_engine(), client=(peer, 5000), base_url=f"http://{host}:8000")


ROWS = [
    ("127.0.0.1", "127.0.0.1"),
    ("localhost", "127.0.0.1"),
    (NAME, "127.0.0.1"),
    (LAN, LAN),
]


@pytest.mark.parametrize("host,peer", ROWS, ids=["ip", "localhost", "name", "lan"])
def test_the_console_on_this_mac_writes(host, peer):
    origin = {"origin": f"http://{host}:8000"}
    assert (
        _client(host, peer).post("/v1/models/load", headers=origin).status_code == 200
    )


@pytest.mark.parametrize("host,peer", ROWS, ids=["ip", "localhost", "name", "lan"])
def test_a_program_without_an_origin_writes(host, peer):
    assert _client(host, peer).post("/v1/models/load").status_code == 200


@pytest.mark.parametrize("keys", [False, True])
def test_a_page_of_another_local_port_does_not(keys):
    if keys:
        key_store.get_store().create("k", ["infer"])
    c = _client()
    other = {"origin": "http://localhost:3000"}
    r = c.post("/v1/models/load", headers=other)
    assert r.status_code == 403 and "Origin differs from Host" in r.text
    r = c.patch(
        "/v1/yunshu/config",
        json={"settings": {"YUNSHU_AUTH_DISABLED": True}},
        headers=other,
    )
    assert r.status_code == 403
    if not keys:  # inference is open to everyone there, a local web app included
        assert c.post("/v1/chat/completions", headers=other).status_code == 200


@pytest.mark.parametrize("name", ["YUNSHU_AUTH_DISABLED", "YUNSHU_AUTH_TOKEN"])
def test_the_auth_switch_and_token_need_a_credential_also_here(name):
    value = True if name.endswith("DISABLED") else "x" * 24
    r = _client().patch("/v1/yunshu/config", json={"settings": {name: value}})
    assert r.status_code == 403 and "admin key or the token" in r.text
    _rec, secret = key_store.get_store().create("root", ["admin"])
    r = _client().patch(
        "/v1/yunshu/config",
        json={"settings": {name: value}, "dry_run": True},
        headers={"authorization": f"Bearer {secret}"},
    )
    assert r.status_code == 200, r.text


def test_a_socket_from_another_origin_is_not_this_mac():
    class Conn:
        scope = {"type": "websocket"}
        client = type("C", (), {"host": "127.0.0.1"})()

        def __init__(self, origin):
            self.headers = {"host": "127.0.0.1:8000", "origin": origin}

    assert not lo.local_operator(Conn("http://localhost:3000"))
    assert lo.local_operator(Conn("http://127.0.0.1:8000"))


def test_the_console_applies_the_rule_before_it_forwards():
    seen = []
    upstream_app = FastAPI()

    @upstream_app.api_route("/{path:path}", methods=["GET", "POST"])
    async def anything(path: str):
        seen.append(path)
        return {}

    upstream = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=upstream_app),
        base_url="http://127.0.0.1:8000",
    )
    app = console.create_app("http://127.0.0.1:8000", client=upstream, poll=False)
    c = TestClient(app, client=("127.0.0.1", 5000), base_url="http://127.0.0.1:8100")
    other = {"origin": "http://localhost:3000"}
    r = c.post("/v1/models/load", headers=other)
    assert r.status_code == 403 and "Origin differs from Host" in r.text
    assert seen == []
    own = {"origin": "http://127.0.0.1:8100"}
    assert c.post("/v1/models/load", headers=own).status_code == 200
    assert c.post("/v1/models/load").status_code == 200  # a program
    assert (
        c.post(
            "/v1/models/load", headers={**other, "authorization": "Bearer k"}
        ).status_code
        == 200
    )  # the engine judges the credential
    assert c.get("/v1/models", headers=other).status_code == 200
    with pytest.raises(Exception):  # noqa: B017, PT011 - the upgrade is refused
        with c.websocket_connect("/v1/realtime", headers=other):
            pass
