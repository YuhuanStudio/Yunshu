"""Request media and MCP connector URLs refuse the same private spellings web_fetch does (the list of
``test_ssrf_address_forms``), and a public host that redirects to one of them is not followed there."""

from __future__ import annotations

import socket

import httpx
import pytest
from test_ssrf_address_forms import PRIVATE_FORMS, PUBLIC

from yunshu_engine.mcp_connection import McpConnection, McpError
from yunshu_engine.netguard import UrlNotAllowedError, download_to_file

pytestmark = pytest.mark.asyncio


def recording(handler=lambda req: httpx.Response(200, text="reached")):
    sent: list[httpx.Request] = []

    def take(req):
        sent.append(req)
        return handler(req)

    return httpx.AsyncClient(transport=httpx.MockTransport(take)), sent


@pytest.mark.parametrize("url", PRIVATE_FORMS)
async def test_request_media_refuses_a_private_address(url, tmp_path):
    client, sent = recording()
    with pytest.raises((ValueError, socket.gaierror)):
        await download_to_file(
            url, str(tmp_path / "m"), max_bytes=100, timeout=5, client=client
        )
    assert not sent


@pytest.mark.parametrize("url", PRIVATE_FORMS)
async def test_an_mcp_server_named_in_a_request_refuses_a_private_address(url):
    client, sent = recording()
    conn = McpConnection(url, client=client, allow_private=False, timeout=5)
    with pytest.raises((McpError, UrlNotAllowedError, socket.gaierror)):
        await conn.connect()
    assert not sent


def to_loopback(req):
    return httpx.Response(302, headers={"location": "http://127.0.0.1/secret"})


async def test_a_redirect_to_a_private_address_is_not_followed(tmp_path):
    client, sent = recording(to_loopback)
    with pytest.raises(ValueError, match="SSRF blocked"):
        await download_to_file(
            f"http://{PUBLIC}/a",
            str(tmp_path / "m"),
            max_bytes=100,
            timeout=5,
            client=client,
        )
    assert len(sent) == 1
    client, sent = recording(to_loopback)
    conn = McpConnection(
        f"http://{PUBLIC}/mcp", client=client, allow_private=False, timeout=5
    )
    with pytest.raises(McpError):
        await conn.connect()
    assert sent and all(r.url.host == PUBLIC for r in sent)
