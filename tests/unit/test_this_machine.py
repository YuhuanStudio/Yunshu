"""This Mac is recognised by the peer's address, including its own LAN address; no header makes a remote one so."""

import pytest
from starlette.requests import Request

from yunshu_gateway import local_operator as lo
from yunshu_gateway.net import loopback

MINE, OTHER = "192.0.2.2", "192.0.2.20"


@pytest.fixture(autouse=True)
def _mine(monkeypatch):
    monkeypatch.setattr(loopback, "is_own_address", lambda h: h == MINE)


def _request(peer, host, **headers):
    raw = [(b"host", host.encode())]
    raw += [(k.replace("_", "-").encode(), v.encode()) for k, v in headers.items()]
    return Request(
        {
            "type": "http",
            "method": "GET",
            "path": "/",
            "headers": raw,
            "client": (peer, 1),
        }
    )


def test_this_mac_by_its_own_address_directly_and_through_the_console():
    assert lo.local_operator(_request(MINE, f"{MINE}:8000"))
    assert lo.local_operator(
        _request("127.0.0.1", "127.0.0.1:8000", x_forwarded_for=MINE)
    )
    assert not lo.remote_caller(_request(MINE, f"{MINE}:8000"))


@pytest.mark.parametrize(
    "request_",
    [
        (OTHER, f"{MINE}:8000", {}),
        (OTHER, "127.0.0.1:8000", {"x_forwarded_for": "127.0.0.1"}),
        (OTHER, "127.0.0.1:8000", {"x_forwarded_for": MINE}),
        ("127.0.0.1", "127.0.0.1:8000", {"x_forwarded_for": OTHER}),
        (MINE, "rebound.example", {}),
        (MINE, f"{MINE}:8000", {"origin": "http://192.0.2.1"}),
    ],
)
def test_no_header_makes_a_remote_or_foreign_caller_this_mac(request_):
    peer, host, headers = request_
    assert not lo.local_operator(_request(peer, host, **headers))


def test_a_socket_can_only_be_bound_to_an_own_address(monkeypatch):
    monkeypatch.undo()
    assert loopback.is_own_address("127.0.0.1")
    assert not loopback.is_own_address("192.0.2.20")
    assert not loopback.is_own_address("0.0.0.0")
