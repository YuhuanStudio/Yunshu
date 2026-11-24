"""web_fetch / netguard refuse every spelling of a private address, and connect to the address they checked.

The cases are the ways one loopback / metadata / private host is written: IPv6 literals, IPv4-mapped IPv6, decimal / hex /
short IPv4 forms (resolved by the platform's own getaddrinfo, no network), localhost, trailing-dot names, and a
name that resolves to a public address at the check and a private one afterwards (DNS rebinding)."""

from __future__ import annotations

import socket

import httpx
import pytest

from yunshu_engine.netguard import UrlNotAllowedError, resolve_target
from yunshu_gateway.server_tools import webfetch

pytestmark = pytest.mark.asyncio

PUBLIC = "93.184.216.34"

PRIVATE_FORMS = [
    "http://127.0.0.1/",
    "http://[::1]/",
    "http://[fd00::1]/",
    "http://[fe80::1]/",
    "http://[::ffff:127.0.0.1]/",
    "http://[::ffff:7f00:1]/",
    "http://[::ffff:169.254.169.254]/",
    "http://[::]/",
    "http://0.0.0.0/",
    "http://169.254.169.254/latest/meta-data/",
    "http://10.1.2.3/",
    "http://172.16.0.1/",
    "http://192.168.1.1/",
    "http://100.64.0.1/",
    "http://2130706433/",  # decimal 127.0.0.1
    "http://0x7f000001/",  # hex
    "http://127.1/",  # short form
    "http://localhost/",
    "http://localhost./",
]


@pytest.mark.parametrize("url", PRIVATE_FORMS)
async def test_every_spelling_of_a_private_address_is_refused(url):
    try:
        with pytest.raises(UrlNotAllowedError):
            await resolve_target(url, allow_private=False)
    except socket.gaierror:  # pragma: no cover
        pytest.skip("the platform resolver does not accept this form")


@pytest.mark.parametrize("url", PRIVATE_FORMS)
async def test_fetch_url_reports_url_not_allowed_without_sending_a_request(url):
    sent = []

    def handler(req):
        sent.append(req)
        return httpx.Response(200, text="should not be reached")

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    with pytest.raises(webfetch.FetchError) as e:
        await webfetch.fetch_url(url, client=client)
    assert e.value.code == "url_not_allowed"
    assert not sent


async def test_allow_private_setting_opens_the_same_forms(monkeypatch):
    monkeypatch.setenv("YUNSHU_WEB_FETCH_ALLOW_PRIVATE", "1")
    tgt = await resolve_target("http://[::1]/", allow_private=True)
    assert tgt.ip == "::1"


async def test_a_name_that_rebinds_after_the_check_is_still_fetched_by_the_checked_address(
    monkeypatch,
):
    answers = [PUBLIC, "127.0.0.1"]
    calls = []

    def gai(host, port, *a, **k):
        calls.append(host)
        ip = answers[min(len(calls) - 1, len(answers) - 1)]
        return [(socket.AF_INET, socket.SOCK_STREAM, 0, "", (ip, port or 0))]

    monkeypatch.setattr(socket, "getaddrinfo", gai)
    seen = []

    def handler(req):
        seen.append(req)
        return httpx.Response(200, text="ok", headers={"content-type": "text/plain"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    await webfetch.fetch_url("https://rebind.example/x", client=client)
    assert len(calls) == 1  # resolved once
    assert {r.url.host for r in seen} == {
        PUBLIC
    }  # connected to the checked address, never to 127.0.0.1
    assert {r.headers["host"] for r in seen} == {"rebind.example"}


async def test_a_public_literal_is_not_refused():
    tgt = await resolve_target(f"http://{PUBLIC}/", allow_private=False)
    assert tgt.ip == PUBLIC
