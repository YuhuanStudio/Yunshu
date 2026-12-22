"""The coding agent answers only this Mac, whatever key a LAN caller holds, unless the operator allows it."""

import pytest
from fastapi import HTTPException, Request

from yunshu_console.agent.routes import check_agent_access
from yunshu_gateway.net import loopback

TOKEN = "admin-token-0123456789"


def _request(peer: str, listener: str, host: str, token: str | None, extra=()):
    headers = [(b"host", host.encode()), *extra]
    if token:
        headers.append((b"authorization", f"Bearer {token}".encode()))
    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/yunshu/agent/sessions",
            "query_string": b"",
            "headers": headers,
            "client": (peer, 50000),
            "server": (listener, 8100),
        }
    )


@pytest.fixture(autouse=True)
def _env(monkeypatch, tmp_path):
    monkeypatch.setenv("YUNSHU_AUTH_TOKEN", TOKEN)
    monkeypatch.setattr("yunshu_common.keys.default_path", lambda: tmp_path / "k.json")
    monkeypatch.delenv("YUNSHU_AGENT_FROM_LAN", raising=False)
    monkeypatch.delenv("YUNSHU_AUTH_DISABLED", raising=False)
    monkeypatch.setattr(loopback, "is_own_address", lambda h: h == "192.0.2.2")


def test_a_lan_admin_is_refused_by_default(monkeypatch):
    lan = _request("192.0.2.50", "192.0.2.2", "192.0.2.2:8100", TOKEN)
    with pytest.raises(HTTPException) as err:
        check_agent_access(lan)
    assert err.value.status_code == 403
    monkeypatch.setenv("YUNSHU_AGENT_FROM_LAN", "1")
    check_agent_access(lan)


def test_this_mac_by_loopback_and_by_its_own_address():
    check_agent_access(_request("127.0.0.1", "127.0.0.1", "127.0.0.1:8100", None))
    check_agent_access(_request("192.0.2.2", "192.0.2.2", "192.0.2.2:8100", None))


@pytest.mark.parametrize(
    "request_",
    [
        # a page on another name pointed at this Mac, and a proxy forwarding someone else
        ("192.0.2.2", "192.0.2.2", "rebound.example:8100", ()),
        (
            "192.0.2.2",
            "192.0.2.2",
            "192.0.2.2:8100",
            ((b"x-forwarded-for", b"192.0.2.9"),),
        ),
    ],
)
def test_its_own_address_is_not_enough_for_a_foreign_name_or_a_proxy(request_):
    peer, listener, host, extra = request_
    with pytest.raises(HTTPException):
        check_agent_access(_request(peer, listener, host, None, extra))
