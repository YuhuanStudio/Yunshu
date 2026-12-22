"""The owner's setup, end to end through both processes: engine and console on one Mac, both listening on the
network, API keys configured, a laptop using both with a key, the Mac itself using the console without one."""

import httpx
import pytest
from fastapi.testclient import TestClient

from tests.support.api_keys_support import H, make_app
from yunshu_common import engine_record
from yunshu_console import app as console
from yunshu_console import credentials
from yunshu_gateway.routers.yunshu import status
from yunshu_gateway.security import key_store

MAC, LAPTOP = "192.0.2.2", "192.0.2.20"  # documentation addresses


@pytest.fixture
def setup(tmp_path, monkeypatch):
    for name in ("YUNSHU_AUTH_TOKEN", "YUNSHU_AUTH_DISABLED", "YUNSHU_ALLOWED_HOSTS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("YUNSHU_HOST", "0.0.0.0")
    path = tmp_path / "keys.json"
    monkeypatch.setenv("YUNSHU_HOME", str(tmp_path))
    monkeypatch.setattr(console, "_KEYS", None)
    store = key_store.configure(path)
    keys = {
        "laptop": store.create("laptop", ["admin"])[1],
        "phone": store.create("phone", ["infer"])[1],
        # what an installed console has: the environment's infer key
        "console": store.create("console", ["infer"])[1],
    }
    engine_record.write(8000)
    creds = credentials.Credentials(keys["console"], None)
    lent = creds.lent("http://127.0.0.1:8000")
    assert lent == keys["console"]
    keys["collector"] = creds.collector("http://127.0.0.1:8000")
    engine = make_app()
    engine.include_router(status.router, prefix="/v1")
    upstream = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=engine, client=("127.0.0.1", 40000)),
        base_url="http://127.0.0.1:8000",
    )
    app = console.create_app(
        "http://127.0.0.1:8000",
        client=upstream,
        poll=False,
        bind_host="0.0.0.0",
        engine_token=lent,
    )
    yield engine, app, keys
    key_store._store = None


def _caller(app, peer: str, listener: str, port: int):
    async def on_socket(scope, receive, send):
        if scope["type"] in ("http", "websocket"):
            scope = {**scope, "server": (listener, port)}
        await app(scope, receive, send)

    return TestClient(
        on_socket, client=(peer, 50000), base_url=f"http://{listener}:{port}"
    )


def _codes(c, headers=None):
    return {
        "chat": c.post("/v1/chat/completions", headers=headers).status_code,
        "status": c.get("/v1/yunshu/status", headers=headers).status_code,
        "keys": c.get("/v1/yunshu/keys", headers=headers).status_code,
        "load": c.post("/v1/models/load", headers=headers).status_code,
    }


ALL = {"chat": 200, "status": 200, "keys": 200, "load": 200}
CLIENT = {"chat": 200, "status": 200, "keys": 403, "load": 403}
NONE = {"chat": 401, "status": 401, "keys": 401, "load": 401}


def test_the_laptop_through_the_console(setup):
    _engine, app, keys = setup
    c = _caller(app, LAPTOP, MAC, 8100)
    assert _codes(c, H(keys["laptop"])) == ALL
    assert _codes(c, H(keys["phone"])) == CLIENT
    assert _codes(c) == NONE
    # the console's own history, which the laptop's admin key reads
    assert (
        c.get("/v1/yunshu/requests/history", headers=H(keys["laptop"])).status_code
        == 200
    )
    assert c.get("/v1/yunshu/requests/history").status_code == 401


def test_clients_with_a_key_on_the_engine_port(setup):
    engine, _app, keys = setup
    c = _caller(engine, LAPTOP, MAC, 8000)
    assert _codes(c, H(keys["laptop"])) == ALL
    assert _codes(c, H(keys["phone"])) == CLIENT
    assert _codes(c) == NONE


def test_the_mac_itself_without_a_key(setup):
    _engine, app, _keys = setup
    # pages need no credential, the Playground is lent the infer key
    assert _codes(_caller(app, "127.0.0.1", "127.0.0.1", 8100)) == ALL
