"""With a working admin key, keys, settings, CORS and model registration ask for it on this Mac too."""

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from yunshu_console import app as console
from yunshu_gateway.auth_guard import check_permission, is_owner
from yunshu_gateway.middleware.auth import AuthMiddleware
from yunshu_gateway.security import key_store

WRITES = [
    ("POST", "/v1/yunshu/keys"),
    ("DELETE", "/v1/yunshu/keys/abc"),
    ("PATCH", "/v1/yunshu/config"),
    ("PATCH", "/v1/yunshu/cors"),
    ("POST", "/v1/yunshu/models/register"),
    ("DELETE", "/v1/yunshu/models/register/m"),
    ("POST", "/v1/yunshu/downloads"),
]
FREE = [
    ("GET", "/v1/yunshu/keys"),
    ("POST", "/v1/yunshu/warmup"),
    ("DELETE", "/v1/yunshu/downloads/j"),
    ("POST", "/v1/yunshu/downloads/j/pause"),
    ("POST", "/v1/yunshu/downloads/j/resume"),
    ("POST", "/v1/yunshu/downloads/j/first"),
]


@pytest.fixture(autouse=True)
def store(monkeypatch, tmp_path):
    for name in ("YUNSHU_AUTH_TOKEN", "YUNSHU_AUTH_DISABLED"):
        monkeypatch.delenv(name, raising=False)
    s = key_store.KeyStore(tmp_path / "keys.json")
    monkeypatch.setattr(key_store, "get_store", lambda: s)
    return s


def client():
    app = FastAPI()

    @app.api_route("/{path:path}", methods=["GET", "POST", "PATCH", "DELETE"])
    async def anything(path: str, request: Request):
        check_permission(request, "admin")
        return {}

    app.add_middleware(AuthMiddleware)
    return TestClient(app, client=("127.0.0.1", 5000), base_url="http://127.0.0.1:8000")


def test_an_admin_key_is_asked_for(store):
    store.create("app", ["infer"])
    c = client()
    for method, path in WRITES + FREE:  # no admin key yet: the console on this Mac
        assert c.request(method, path).status_code == 200, (method, path)
    _rec, secret = store.create("root", ["admin"])
    for method, path in WRITES:
        r = c.request(method, path)
        assert r.status_code == 401 and "admin API key exists" in r.text, (method, path)
        r = c.request(method, path, headers={"authorization": f"Bearer {secret}"})
        assert r.status_code == 200, (method, path)
    for method, path in FREE:
        assert c.request(method, path).status_code == 200, (method, path)


def test_a_disabled_admin_key_asks_for_nothing(store):
    rec, _secret = store.create("root", ["admin"])
    store.update(rec.id, {"enabled": False})
    assert client().post("/v1/yunshu/keys").status_code == 200


def test_the_console_lends_no_credential_to_these_writes(store, monkeypatch):
    monkeypatch.setenv("YUNSHU_AUTH_TOKEN", "engine-token")
    store.create("root", ["admin"])

    class Conn:
        client = type("C", (), {"host": "127.0.0.1"})()
        headers = {"host": "127.0.0.1:8100"}
        scope: dict = {}

        def __init__(self, path, method):
            self.url = type("U", (), {"path": path})()
            self.method = method

    for method, path in WRITES:
        assert not console._lend_token(Conn(path, method), "engine-token")
    assert console._lend_token(Conn("/v1/yunshu/keys", "GET"), "engine-token")


def test_an_admin_key_from_this_mac_is_the_owner_and_from_the_network_is_not(store):
    app = FastAPI()

    @app.patch("/v1/yunshu/config")
    async def config(request: Request):
        check_permission(request, "admin")
        return {"owner": is_owner(request), "actor": request.state.actor}

    app.add_middleware(AuthMiddleware)
    rec, secret = store.create("root", ["admin"])
    headers = {"authorization": f"Bearer {secret}"}
    for peer, host, owner in (
        ("127.0.0.1", "127.0.0.1:8000", True),
        ("192.0.2.7", "192.0.2.1:8000", False),
    ):
        c = TestClient(app, client=(peer, 5000), base_url=f"http://{host}")
        got = c.patch("/v1/yunshu/config", headers=headers).json()
        assert got == {"owner": owner, "actor": f"key:{rec.id}"}


def test_the_console_lends_a_static_token_to_no_guarded_write(store, monkeypatch):
    monkeypatch.setenv("YUNSHU_AUTH_TOKEN", "engine-token")

    class Conn:
        client = type("C", (), {"host": "127.0.0.1"})()
        headers = {"host": "127.0.0.1:8100"}
        scope: dict = {}

        def __init__(self, path, method):
            self.url = type("U", (), {"path": path})()
            self.method = method

    for method, path in WRITES:
        assert not console._lend_token(Conn(path, method), "engine-token")
    assert console._lend_token(Conn("/v1/yunshu/config", "GET"), "engine-token")
    assert console._lend_token(Conn("/v1/models/load", "POST"), "engine-token")


def test_state_directory_takes_the_caches_and_is_denied_to_the_sandbox(
    monkeypatch, tmp_path
):
    from yunshu_engine import settings, vision_ocr
    from yunshu_engine.ane import small_models
    from yunshu_gateway.sandbox import srt

    monkeypatch.setenv("YUNSHU_HOME", str(tmp_path / "state"))
    state = str(tmp_path / "state")
    for name in (
        "YUNSHU_TTS_CACHE_DIR",
        "YUNSHU_WEB_SEARCH_HEALTH_FILE",
        "YUNSHU_CODE_EXECUTION_ROOT",
    ):
        monkeypatch.delenv(name, raising=False)
        assert settings.get(name).startswith(state + "/"), name
    assert str(vision_ocr.default_cache()).startswith(state)
    assert str(small_models.default_cache()).startswith(state)
    made = srt.build_settings(tmp_path / "boxes" / "c1")
    assert state not in made["filesystem"]["denyRead"]  # "/" covers it
    monkeypatch.setenv("YUNSHU_HOME", "/usr/local/yunshu-state")
    made = srt.build_settings(tmp_path / "boxes" / "c1")
    assert "/usr/local/yunshu-state" in made["filesystem"]["denyRead"]
