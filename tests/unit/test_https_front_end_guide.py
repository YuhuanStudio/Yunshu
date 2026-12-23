"""What the HTTPS guide says about a proxy on this Mac (B-152): its caller is remote, not this Mac's operator."""

from __future__ import annotations

import asyncio

import pytest
from starlette.requests import Request
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

from yunshu_gateway.local_operator import this_machine


def _is_operator(headers: dict[str, str]) -> bool:
    """A request from a proxy on 127.0.0.1, through uvicorn's defaults as both processes run it."""
    seen = {}

    async def app(scope, receive, send):
        seen["local"] = this_machine(Request(scope))

    scope = {
        "type": "http",
        "method": "GET",
        "path": "/",
        "scheme": "http",
        "client": ("127.0.0.1", 50000),
        "server": ("127.0.0.1", 8100),
        "headers": [(k.encode(), v.encode()) for k, v in headers.items()],
    }
    asyncio.run(ProxyHeadersMiddleware(app, "127.0.0.1")(scope, None, None))
    return seen["local"]


@pytest.mark.parametrize("name", ["mymac.local", "mymac.example.ts.net"])
def test_a_caller_behind_the_proxy_is_not_this_mac(name):
    proxied = {
        "host": name,
        "x-forwarded-for": "100.64.0.2",
        "x-forwarded-proto": "https",
    }
    assert not _is_operator(proxied)


def test_a_forwarder_without_the_header_looks_like_this_mac():
    """The guide's warning (ssh -L, a plain TCP proxy)."""
    assert _is_operator({"host": "127.0.0.1:8100"})
