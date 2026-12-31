"""Hardening: who counts as the person at this Mac, and when the console's agent asks for a key."""

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from starlette.datastructures import Headers

from yunshu_gateway.local_operator import local_operator, owner_rule


def _request(headers: dict, peer: str = "127.0.0.1", method: str = "GET"):
    return SimpleNamespace(
        client=SimpleNamespace(host=peer),
        headers=Headers({"host": "127.0.0.1:8100", **headers}),
        method=method,
        scope={"type": "http", "scheme": "http"},
    )


def test_a_direct_caller_on_this_mac_is_still_the_owner(monkeypatch):
    monkeypatch.delenv("YUNSHU_BEHIND_PROXY", raising=False)
    assert local_operator(_request({}))
    # the console process adds the browser's address
    assert local_operator(_request({"x-forwarded-for": "127.0.0.1"}))


@pytest.mark.parametrize(
    "header",
    ["via", "x-forwarded-proto", "x-forwarded-host", "cf-connecting-ip", "forwarded"],
)
def test_a_request_a_proxy_passed_on_is_not(header):
    assert not local_operator(_request({header: "127.0.0.1"}))


def test_behind_a_proxy_no_address_is_the_owner(monkeypatch):
    monkeypatch.setenv("YUNSHU_BEHIND_PROXY", "1")
    assert not local_operator(_request({}))
    assert "admin" in owner_rule()


def _console(tmp_path, monkeypatch, bind):
    monkeypatch.setenv("YUNSHU_HOME", str(tmp_path))
    from yunshu_console import app as console

    monkeypatch.setattr(console, "_KEYS", None)
    made = console.create_app("http://127.0.0.1:9", static_dir=tmp_path, bind_host=bind)
    return TestClient(
        made,
        client=("127.0.0.1", 5000),
        base_url="http://127.0.0.1:8100",
        raise_server_exceptions=False,
    )


_AGENT = "/v1/yunshu/agent/harnesses"


def _console_auth(monkeypatch, proxy=""):
    monkeypatch.delenv("YUNSHU_AUTH_DISABLED", raising=False)
    monkeypatch.delenv("YUNSHU_AGENT_FROM_LAN", raising=False)
    monkeypatch.setenv("YUNSHU_AUTH_TOKEN", "server-token")
    monkeypatch.setenv("YUNSHU_BEHIND_PROXY", proxy)


def test_at_home_the_mac_s_own_browser_uses_the_agent_of_a_shared_console(
    tmp_path, monkeypatch
):
    _console_auth(monkeypatch)
    here = _console(tmp_path, monkeypatch, "0.0.0.0")
    assert here.get(_AGENT).status_code == 200
    proxied = here.get(_AGENT, headers={"x-forwarded-proto": "https"})
    assert proxied.status_code == 403 and proxied.json()["code"] == "agent_key_required"
    elsewhere = TestClient(
        here.app,
        client=("203.0.113.5", 5000),
        base_url="http://127.0.0.1:8100",
        raise_server_exceptions=False,
    )
    assert elsewhere.get(_AGENT).status_code == 403


def test_behind_a_proxy_the_agent_asks_for_the_admin_credential(tmp_path, monkeypatch):
    _console_auth(monkeypatch, proxy="1")
    client = _console(tmp_path, monkeypatch, "127.0.0.1")
    key = {"authorization": "Bearer server-token"}
    for headers in ({}, {"authorization": "Bearer nope"}):
        refused = client.get(_AGENT, headers=headers)
        assert refused.json()["code"] == "agent_key_required"
    # no address shows that the caller is at this Mac: the other machines' switch is needed as well
    assert client.get(_AGENT, headers=key).status_code == 403
    monkeypatch.setenv("YUNSHU_AGENT_FROM_LAN", "1")
    assert client.get(_AGENT, headers=key).status_code == 200


def test_an_agent_socket_is_asked_too(monkeypatch):
    import asyncio

    from yunshu_console.app import AgentKeyMiddleware

    _console_auth(monkeypatch, proxy="1")
    sent: list = []

    async def passed(scope, receive, send):
        sent.append("passed")

    async def send(message):
        sent.append(message)

    scope = {"type": "websocket", "path": "/v1/yunshu/agent/x", "headers": []}
    asyncio.run(AgentKeyMiddleware(passed)(scope, None, send))
    assert sent == [{"type": "websocket.close", "code": 1008}]


@pytest.mark.parametrize(
    "headers,proxy", [({"x-forwarded-proto": "https"}, ""), ({}, "1")]
)
def test_the_console_tells_the_engine_what_it_cannot_see_for_itself(
    monkeypatch, headers, proxy
):
    # a WebSocket is forwarded with the two address headers only
    from yunshu_console.app import proxy_headers

    monkeypatch.setenv("YUNSHU_BEHIND_PROXY", proxy)
    sent = proxy_headers(_request(headers))
    assert ("forwarded", "for=unknown") in sent
