"""What an agent is given of the console's engine credential, against the gateway's own key routes and auth."""

from __future__ import annotations

import httpx
import pytest
from fastapi import FastAPI

from tests.unit.test_agent_acp import make  # noqa: F401
from tests.unit.test_agent_routes import serve
from yunshu_console.agent.lease import inference_credential
from yunshu_gateway.middleware.auth import AuthMiddleware
from yunshu_gateway.routers import admin_keys
from yunshu_gateway.security import key_store

TOKEN = "lease-test-token-0123456789abcdef"


@pytest.fixture()
def engine(tmp_path, monkeypatch):
    monkeypatch.setenv("YUNSHU_HOME", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("YUNSHU_AUTH_DISABLED", raising=False)
    monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)
    store = key_store.KeyStore(tmp_path / "keys.json")
    monkeypatch.setattr(key_store, "get_store", lambda: store)
    app = FastAPI()
    app.add_middleware(AuthMiddleware)
    app.include_router(admin_keys.router, prefix="/v1")

    @app.get("/v1/models")
    async def models():
        return {"data": []}

    url, server, thread = serve(app)
    yield url, store
    server.should_exit = True
    thread.join(5)


def get(url, path, key):
    return httpx.get(url + path, headers={"authorization": f"Bearer {key}"}).status_code


async def test_an_admin_credential_is_exchanged_for_an_inference_key_and_back(
    engine, monkeypatch
):
    url, store = engine
    monkeypatch.setenv("YUNSHU_AUTH_TOKEN", TOKEN)
    key, revoke = await inference_credential(url, TOKEN, "abc")
    assert key and key != TOKEN and revoke
    (row,) = store.list_keys()
    assert row["scopes"] == ["infer"] and row["name"] == "agent-abc" and row["expires"]
    assert get(url, "/v1/models", key) == 200
    assert get(url, "/v1/yunshu/keys", key) == 403
    await revoke()
    assert not store.list_keys() and get(url, "/v1/models", key) == 401
    assert get(url, "/v1/models", TOKEN) == 200


async def test_a_credential_without_admin_rights_is_handed_on_as_it_is(
    engine, monkeypatch
):
    url, store = engine
    monkeypatch.setenv("YUNSHU_AUTH_TOKEN", TOKEN)
    _rec, secret = store.create("user", scopes=["infer"])
    assert await inference_credential(url, secret, "abc") == (secret, None)
    assert len(store.list_keys()) == 1


async def test_an_open_engine_gets_no_key_that_would_lock_it(engine):
    url, store = engine
    assert await inference_credential(url, "leftover-token", "abc") == ("", None)
    assert await inference_credential(url, "", "abc") == ("", None)
    assert not store.has_keys()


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
