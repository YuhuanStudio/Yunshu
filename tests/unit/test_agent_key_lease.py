"""What an agent is given of the console's engine credential, against the gateway's own auth and routes: a server with
no key, with an admin key, with a static token, and a caller from another machine."""

from __future__ import annotations

import asyncio

import httpx
import pytest
from fastapi import FastAPI, Request

from tests.unit.test_agent_acp import make  # noqa: F401
from tests.unit.test_agent_routes import serve
from yunshu_console.agent import lease
from yunshu_gateway.middleware.auth import AuthMiddleware
from yunshu_gateway.routers import admin_keys
from yunshu_gateway.security import key_store, session_secrets

TOKEN = "lease-test-token-0123456789abcdef"


@pytest.fixture()
def engine(tmp_path, monkeypatch):
    monkeypatch.setenv("YUNSHU_HOME", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("YUNSHU_AUTH_DISABLED", raising=False)
    monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)
    monkeypatch.setattr(session_secrets, "_live", {})
    store = key_store.KeyStore(tmp_path / "keys.json")
    monkeypatch.setattr(key_store, "get_store", lambda: store)
    app = FastAPI()
    app.add_middleware(AuthMiddleware)
    app.include_router(admin_keys.router, prefix="/v1")

    @app.get("/v1/models")
    async def models(request: Request):
        return {"role": getattr(request.state, "role", None)}

    url, server, thread = serve(app)
    yield url, store
    server.should_exit = True
    thread.join(5)


def get(url, path, key=None):
    headers = {"authorization": f"Bearer {key}"} if key else {}
    return httpx.get(url + path, headers=headers)


@pytest.fixture(params=["static token", "admin key"])
def keyed(engine, monkeypatch, request):
    url, store = engine
    if request.param == "static token":
        monkeypatch.setenv("YUNSHU_AUTH_TOKEN", TOKEN)
        return url, store, TOKEN
    _rec, secret = store.create("me", scopes=["admin", "infer"])
    return url, store, secret


async def test_an_admin_credential_becomes_an_inference_secret_and_no_key(keyed):
    url, store, admin = keyed
    before = [k["id"] for k in store.list_keys()]
    key, revoke = await lease.inference_credential(url, admin, "abc")
    assert key.startswith(lease._PREFIX) and revoke
    # not a key: nothing written, listed or counted, and no change to who needs a key
    assert [k["id"] for k in store.list_keys()] == before
    assert get(url, "/v1/models", key).json() == {"role": "key"}
    assert get(url, "/v1/yunshu/keys", key).status_code == 403
    assert (
        httpx.post(
            url + "/v1/yunshu/session-secrets",
            headers={"authorization": f"Bearer {key}"},
            json={"secret": lease._PREFIX + "x" * 40},
        ).status_code
        == 403
    )
    await revoke()
    assert get(url, "/v1/models", key).status_code == 401
    assert get(url, "/v1/models", admin).status_code == 200


async def test_a_server_without_keys_stays_one(engine):
    url, store = engine
    assert await lease.inference_credential(url, "leftover-token", "abc") == ("", None)
    assert await lease.inference_credential(url, "", "abc") == ("", None)
    # even registering one by hand on this Mac switches nothing on
    httpx.post(
        url + "/v1/yunshu/session-secrets", json={"secret": lease._PREFIX + "x" * 40}
    ).raise_for_status()
    assert not store.has_keys() and not store.path.exists()
    assert get(url, "/v1/models").status_code == 200


async def test_another_machine_registers_only_with_an_admin_credential(engine):
    _url, _store = engine
    app = FastAPI()
    app.add_middleware(AuthMiddleware)
    app.include_router(admin_keys.router, prefix="/v1")
    away = httpx.ASGITransport(app=app, client=("192.0.2.8", 5000))
    async with httpx.AsyncClient(transport=away, base_url="http://192.0.2.7") as c:
        r = await c.post(
            "/v1/yunshu/session-secrets", json={"secret": lease._PREFIX + "x" * 40}
        )
        assert r.status_code in (401, 403)
    assert not session_secrets._live


async def test_a_credential_without_admin_rights_is_handed_on_as_it_is(engine):
    url, store = engine
    _rec, secret = store.create("user", scopes=["infer"])
    assert await lease.inference_credential(url, secret, "abc") == (secret, None)


async def test_the_secret_lapses_unless_renewed_and_renewal_restores_it(
    keyed, monkeypatch
):
    url, _store, admin = keyed
    monkeypatch.setattr(lease, "_RENEW_S", 0.05)
    key, revoke = await lease.inference_credential(url, admin, "abc")
    session_secrets._live.clear()  # as after an engine restart
    for _ in range(200):
        await asyncio.sleep(0.02)
        if session_secrets._live:
            break
    assert get(url, "/v1/models", key).status_code == 200
    await revoke()
    assert session_secrets.register(key, now=0) == session_secrets._TTL_S
    assert session_secrets.lookup(key) is None  # long past


async def test_the_key_goes_when_its_session_goes(make):
    taken: list[str] = []

    async def lend(session):
        async def revoke():
            taken.append(session)

        return "session-key-0123456789", revoke

    mgr, first = await make()
    s = await mgr.create(
        {
            **{
                k: getattr(first.spec, k)
                for k in ("harness", "model", "engine_url", "home")
            },
            "project": str(make.project),
        },
        lend=lend,
    )
    assert s.spec.api_key == "session-key-0123456789"
    await mgr.close(s)
    assert taken == [s.id]
    await mgr.shutdown()
