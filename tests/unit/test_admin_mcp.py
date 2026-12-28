"""Admin MCP HTTP lifecycle, using only disposable configuration and fake servers."""

import json

import httpx
import pytest

from tests.support.oauth_mcp import OAuthMcp
from yunshu_engine.mcp_client import MCPClientManager
from yunshu_engine.mcp_oauth import TokenStore

pytestmark = pytest.mark.asyncio
BASE = "/v1/yunshu/mcp/servers"


@pytest.fixture
async def console(tmp_path, monkeypatch):
    from yunshu_gateway.main import create_app

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("YUNSHU_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("YUNSHU_MCP_CONFIG", str(tmp_path / "mcp.json"))
    monkeypatch.delenv("YUNSHU_MCP_SERVERS", raising=False)
    monkeypatch.setenv("YUNSHU_AUTH_TOKEN", "owner-test")
    monkeypatch.setenv("YUNSHU_AUTH_DISABLED", "false")
    monkeypatch.setenv("YUNSHU_ADMIN_WRITE_EXEC_SETTINGS", "false")
    from yunshu_gateway.security import key_store

    monkeypatch.setattr(key_store, "_store", None)
    app = create_app()
    manager = MCPClientManager()
    manager.start()
    app.state.mcp_client = manager
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, client=("127.0.0.1", 1234)),
        base_url="http://localhost",
        headers={"Authorization": "Bearer owner-test"},
    ) as client:
        yield client, app, tmp_path
    await app.state.mcp_client.disconnect_all()


@pytest.fixture
async def fake():
    s = OAuthMcp()
    yield s
    s.stop()


async def add(client, fake, name="s", **config):
    response = await client.post(
        BASE, json={"name": name, "config": {"url": fake.url, **config}}
    )
    assert response.status_code == 200, response.text
    return response


async def test_http_can_edit_and_reconnect_without_returning_credentials(console, fake):
    client, app, root = console
    assert (await client.get(BASE)).json() == {"servers": []}
    await add(
        client,
        fake,
        headers={"X-Private": "fake-header"},
        auth={"type": "oauth", "client_secret": "fake-secret"},
    )
    await client.post(BASE + "/s/reconnect")
    response = await client.get(BASE)
    assert response.json()["servers"][0]["state"] == "auth_required"
    assert "fake-header" not in response.text and "fake-secret" not in response.text
    changed = await client.put(BASE + "/s", json={"url": fake.url, "enabled": False})
    assert changed.status_code == 200 and changed.json()["state"] == "disabled"
    assert (await client.put(BASE + "/s", json={"url": fake.url})).status_code == 200
    assert (await client.post(BASE + "/s/reconnect")).status_code == 200
    assert (await client.delete(BASE + "/s")).status_code == 200
    assert (await client.get(BASE)).json() == {"servers": []}
    assert not json.loads((root / "mcp.json").read_text())["mcpServers"]


async def test_patch_keeps_headers_and_auth_and_the_row_shows_no_secret(console, fake):
    client, _app, root = console
    await client.post(
        BASE,
        json={
            "name": "s",
            "config": {
                "url": fake.url + "?key=fake-query",
                "headers": {"X-Private": "fake-header"},
                "auth": {"type": "oauth", "client_secret": "fake-secret"},
            },
        },
    )
    patched = await client.patch(
        BASE + "/s", json={"enabled": False, "allowed_tools": [], "auto_approve": ["a"]}
    )
    assert patched.status_code == 200, patched.text
    row = patched.json()
    assert row["state"] == "disabled" and row["url"] == fake.url
    assert row["allowed_tools"] == [] and row["auto_approve"] == ["a"]
    assert row["tool_names"] == []
    assert not any(
        s in patched.text for s in ("fake-header", "fake-secret", "fake-query")
    )
    entry = json.loads((root / "mcp.json").read_text())["mcpServers"]["s"]
    assert entry["headers"] == {"X-Private": "fake-header"}
    assert entry["auth"]["client_secret"] == "fake-secret"
    assert entry["url"].endswith("?key=fake-query")
    again = await client.patch(BASE + "/s", json={"allowed_tools": None})
    assert again.json()["allowed_tools"] is None
    for bad in ({}, {"headers": {}}, {"enabled": "yes"}):
        assert (await client.patch(BASE + "/s", json=bad)).status_code == 400
    assert (
        await client.patch(BASE + "/none", json={"enabled": True})
    ).status_code == 404


@pytest.mark.parametrize(
    "secret",
    [
        {"headers": {"X-Private": "fake-header"}},
        {"auth": {"type": "oauth", "client_secret": "fake-secret"}},
    ],
)
async def test_patch_never_takes_a_saved_secret_to_another_origin(
    console, fake, secret
):
    client, _app, root = console
    await add(client, fake, **secret)
    before = (root / "mcp.json").read_text()
    other = fake.url.replace("127.0.0.1", "localhost")
    assert other != fake.url
    for url in (other, "https://elsewhere.example.com/mcp"):
        refused = await client.patch(BASE + "/s", json={"url": url, "enabled": False})
        assert refused.status_code == 409, refused.text
        assert "Give the headers again" in refused.text
        assert "fake-" not in refused.text
    assert (root / "mcp.json").read_text() == before
    moved = await client.patch(BASE + "/s", json={"url": fake.url + "/next"})
    assert moved.status_code == 200, moved.text


async def test_patch_moves_a_server_without_saved_secrets(console, fake):
    client, _app, _root = console
    await add(client, fake, headers={})
    moved = await client.patch(
        BASE + "/s", json={"url": "https://elsewhere.example.com/mcp", "enabled": False}
    )
    assert moved.status_code == 200, moved.text


async def test_sign_in_survives_replacing_the_manager_and_finishes_by_paste(
    console, fake
):
    client, app, _ = console
    await add(client, fake)
    begun = await client.post(BASE + "/s/login", json={"scopes": ["read"]})
    assert begun.status_code == 200, begun.text
    flow = begun.json()
    path = BASE + "/s/login/" + flow["id"]
    assert (await client.get(path)).json()["state"] == "waiting"
    back = fake.approve(flow["url"])
    await app.state.mcp_client.disconnect_all()
    app.state.mcp_client = MCPClientManager()
    app.state.mcp_client.start()
    wrong = await client.post(
        path + "/finish", json={"callback_url": back.replace("state=", "state=wrong")}
    )
    assert wrong.status_code == 400
    done = await client.post(path + "/finish", json={"callback_url": back})
    assert done.status_code == 200, done.text
    assert done.json()["server"]["state"] == "connected"
    assert (await client.get(path)).json()["state"] == "completed"
    made = TokenStore().load("s", fake.url)
    assert made.scopes == ["read"]
    for secret in (made.access_token, made.refresh_token, made.client_secret):
        if secret:
            assert secret not in done.text + (await client.get(BASE)).text
    assert (
        await client.post(path + "/finish", json={"callback_url": back})
    ).status_code == 409
    assert (await client.post(BASE + "/s/logout")).json()["revoked"] is True
    assert TokenStore().load("s", fake.url) is None


async def test_cancel_and_sign_out_prevent_later_completion(console, fake):
    client, _, _ = console
    await add(client, fake)
    for action in ("cancel", "logout"):
        flow = (await client.post(BASE + "/s/login", json={})).json()
        path = BASE + "/s/login/" + flow["id"]
        back = fake.approve(flow["url"])
        result = (
            await client.delete(path)
            if action == "cancel"
            else await client.post(BASE + "/s/logout")
        )
        assert result.status_code == 200
        assert (
            await client.post(path + "/finish", json={"callback_url": back})
        ).status_code == 409
        assert not fake.bodies("/auth/token")


async def test_admin_and_origin_guards_apply_before_writes(console, fake):
    client, _, root = console
    for headers in (
        {"Authorization": "Bearer wrong"},
        {"Origin": "https://other.example"},
        {"Origin": "https://localhost"},
        {"Forwarded": "for=unknown"},
    ):
        response = await client.post(
            BASE, json={"name": "s", "config": {"url": fake.url}}, headers=headers
        )
        assert response.status_code in (401, 403), response.text
    assert not (root / "mcp.json").exists()
    assert (
        await client.get(BASE, headers={"Authorization": "Bearer wrong"})
    ).status_code in (401, 403)


async def test_stdio_writes_stay_behind_the_execution_setting(console, monkeypatch):
    client, _, _ = console
    entry = {"command": "not-executed", "enabled": False}
    denied = await client.post(BASE, json={"name": "local", "config": entry})
    assert denied.status_code == 403
    monkeypatch.setenv("YUNSHU_ADMIN_WRITE_EXEC_SETTINGS", "true")
    assert (
        await client.post(BASE, json={"name": "local", "config": entry})
    ).status_code == 200
    monkeypatch.setenv("YUNSHU_ADMIN_WRITE_EXEC_SETTINGS", "false")
    assert (
        await client.put(BASE + "/local", json={"url": "https://example.test/mcp"})
    ).status_code == 403
    assert (await client.delete(BASE + "/local")).status_code == 403
    assert (await client.post(BASE + "/local/reconnect")).status_code == 403


async def test_an_inference_key_cannot_manage_servers_or_sign_ins(console, fake):
    from yunshu_gateway.security import key_store

    client, _, _ = console
    _, infer = key_store.get_store().create("inference", scopes=["infer"])
    await add(client, fake)
    flow = (await client.post(BASE + "/s/login", json={})).json()
    path = BASE + "/s/login/" + flow["id"]
    headers = {"Authorization": "Bearer " + infer}
    for method, url, body in (
        ("GET", BASE, None),
        ("POST", BASE, {"name": "other", "config": {"url": fake.url}}),
        ("PUT", BASE + "/s", {"url": fake.url}),
        ("DELETE", BASE + "/s", None),
        ("POST", BASE + "/s/reconnect", None),
        ("POST", BASE + "/s/login", {}),
        ("GET", path, None),
        ("POST", path + "/finish", {"callback_url": fake.approve(flow["url"])}),
        ("DELETE", path, None),
        ("POST", BASE + "/s/logout", None),
    ):
        response = await client.request(method, url, json=body, headers=headers)
        assert response.status_code == 403, response.text
    assert not fake.bodies("/auth/token")


async def test_disabled_servers_are_never_contacted_by_reconnect(console, fake):
    client, _, _ = console
    await add(client, fake, enabled=False)
    response = await client.post(BASE + "/s/reconnect")
    assert response.status_code == 200 and response.json()["state"] == "disabled"
    assert not fake.requests


async def test_wrong_ids_and_malformed_input_do_not_consume_a_pending_attempt(
    console, fake
):
    client, _, _ = console
    await add(client, fake)
    flow = (await client.post(BASE + "/s/login", json={})).json()
    path = BASE + "/s/login/" + flow["id"]
    assert (await client.delete(BASE + "/s/login/wrong")).status_code == 404
    assert (
        await client.post(path + "/finish", json={"callback_url": "bad"})
    ).status_code == 400
    assert (await client.get(path)).json()["state"] == "waiting"
    assert (
        await client.post(BASE + "/s/login", json={"scopes": "not-a-list"})
    ).status_code == 400
    assert (await client.put(BASE + "/s", content="not-json")).status_code == 400
    assert (
        await client.post(BASE, json={"name": "s", "config": {"url": fake.url}})
    ).status_code == 409
    assert (await client.delete(BASE + "/no-server")).status_code == 404
    assert not fake.bodies("/auth/token")


async def test_pasted_codes_and_saved_secrets_never_enter_http_logs(
    console, fake, caplog
):
    import logging
    from urllib.parse import parse_qs, urlsplit

    client, _, _ = console
    await add(client, fake)
    begun = (await client.post(BASE + "/s/login", json={})).json()
    back = fake.approve(begun["url"])
    caplog.clear()
    caplog.set_level(logging.DEBUG)
    result = await client.post(
        BASE + "/s/login/" + begun["id"] + "/finish", json={"callback_url": back}
    )
    assert result.status_code == 200, result.text
    made = TokenStore().load("s", fake.url)
    query = parse_qs(urlsplit(back).query)
    for secret in (
        made.access_token,
        made.refresh_token,
        query["state"][0],
        query["code"][0],
        back,
    ):
        assert secret not in result.text + caplog.text


async def test_storage_failure_is_a_generic_http_error_and_closes_the_listener(
    console, fake, monkeypatch
):
    client, _, _ = console
    await add(client, fake)

    def full(*args):
        raise OSError("private-storage-detail")

    monkeypatch.setattr(TokenStore, "save_waiting", full)
    response = await client.post(BASE + "/s/login", json={})
    assert response.status_code == 500 and "private-storage-detail" not in response.text
    assert not TokenStore().waiting("s", fake.url).exists()


async def test_the_registered_route_probe_exercises_the_complete_fake_lifecycle(
    tmp_path, monkeypatch
):
    from contextlib import asynccontextmanager

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from tests.support.harness_path import use_harness
    from yunshu_gateway.middleware.auth import AuthMiddleware
    from yunshu_gateway.routers import admin_mcp
    from yunshu_gateway.security import key_store

    use_harness()
    import route_checks

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("YUNSHU_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("YUNSHU_MCP_CONFIG", str(tmp_path / "mcp.json"))
    monkeypatch.setenv("YUNSHU_AUTH_TOKEN", "probe-owner")
    monkeypatch.setenv("YUNSHU_AUTH_DISABLED", "false")
    monkeypatch.delenv("YUNSHU_MCP_SERVERS", raising=False)
    monkeypatch.setattr(key_store, "_store", None)

    @asynccontextmanager
    async def lifespan(app):
        app.state.mcp_client = MCPClientManager()
        app.state.mcp_client.start()
        yield
        await app.state.mcp_client.disconnect_all()

    app = FastAPI(lifespan=lifespan)
    app.add_middleware(AuthMiddleware)
    app.include_router(admin_mcp.router, prefix="/v1")
    with TestClient(app, base_url="http://localhost") as client:
        context = route_checks.Ctx(
            url="http://localhost",
            token="probe-owner",
            model="unused",
            kind="text",
            home=str(tmp_path),
            http=client,
        )
        route_checks.REGISTRY["configured_mcp_management"].fn(context)
        assert context.notes["configured_mcp_management"]["revoked"]
