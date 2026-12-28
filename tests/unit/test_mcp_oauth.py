"""Signing in to an MCP server: any server that follows the specification, no answer believed before its sender is
known, no token outside its file and its server."""

import asyncio
import json
import logging
import os
import stat
import sys
import time
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

from tests.support.oauth_mcp import OAuthMcp
from yunshu_engine import mcp_client, mcp_oauth
from yunshu_engine.mcp_client import MCPCallError, MCPClientManager, parse_server
from yunshu_engine.mcp_oauth import (
    AuthSettings,
    Credentials,
    OAuthProvider,
    SignIn,
    SignInError,
    TokenStore,
    parse_challenge,
    sign_out,
)

pytestmark = pytest.mark.asyncio


@pytest.fixture
def server():
    made = []

    def start(**kw):
        made.append(OAuthMcp(**kw))
        return made[-1]

    yield start
    for s in made:
        s.stop()


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("YUNSHU_HOME", str(tmp_path))
    return TokenStore()


async def signed_in(s, store, name="s", **kw):
    sign_in = SignIn(name, s.url, store=store, **kw)
    url = await sign_in.start()
    waiting = asyncio.ensure_future(sign_in.wait())
    answer = await s.browse(url)
    assert answer.status_code == 200, answer.text
    return await waiting


async def pool(tmp_path, servers):
    path = tmp_path / "mcp.json"
    path.write_text(json.dumps({"mcpServers": servers}))
    m = MCPClientManager()
    m.start(str(path))
    return m


async def until(check, seconds=6.0):
    for _ in range(int(seconds / 0.02)):
        if check():
            return
        await asyncio.sleep(0.02)
    raise AssertionError("it did not happen")


# ── two unlike servers, one way ──

UNLIKE = {
    "public client, described beside its path": {},
    "secret client, OpenID, names itself, knows localhost only": {
        "header": False,
        "described_at": "root",
        "metadata_at": "appended",
        "issuer_path": "/tenant/7",
        "methods": ("client_secret_basic",),
        "takes_host": "localhost",
        "sends_iss": True,
        "rotates": False,
        "scopes": ("files:read", "offline_access"),
        "tools": ("list_files", "read_file"),
    },
    "secret in the form, OpenID in front, its own authority": {
        "described_at": "nowhere",
        "metadata_at": "openid",
        "issuer_path": "",
        "methods": ("client_secret_post",),
        "lifetime": None,
    },
}


@pytest.mark.parametrize("kind", UNLIKE)
async def test_sign_in_use_and_sign_out(server, store, tmp_path, kind):
    s = server(**UNLIKE[kind])
    if s.described_at == "nowhere":
        s.resource = s.url
    made = await signed_in(
        s, store, scopes=["read"] if s.described_at == "nowhere" else None
    )
    assert made.issuer == s.issuer and made.resource == s.resource

    m = await pool(tmp_path, {"s": {"url": s.url}})
    try:
        tools = await m.server("s").list_tools()
        assert tuple(t.name for t in tools) == s.tools
        assert (await m.server("s").call_tool(s.tools[0], {})).text == "done"
    finally:
        await m.disconnect_all()

    assert await sign_out("s", s.url, store) is True
    assert not s.access and store.load("s", s.url) is None
    assert await sign_out("s", s.url, store) is None


async def test_the_registration_says_what_the_specification_asks(server, store):
    s = server()
    await signed_in(s, store)
    [body] = s.bodies("/auth/register")
    [uri] = body.pop("redirect_uris")
    assert urlsplit(uri).hostname == "127.0.0.1" and urlsplit(uri).path == "/callback"
    assert body == {
        "client_name": "Yunshu",
        "grant_types": ["authorization_code", "refresh_token"],
        "response_types": ["code"],
        "token_endpoint_auth_method": "none",
        "application_type": "native",
        "scope": "read write",
    }


async def test_fewer_rights_may_be_asked_for(server, store):
    s = server()
    made = await signed_in(s, store, settings=AuthSettings.read({"scopes": ["read"]}))
    assert made.scopes == ["read"] and s.access[made.access_token] == ["read"]


async def test_a_client_registered_by_hand_is_used_as_it_is(server, store):
    s = server(overrides={"registration_endpoint": None})
    with pytest.raises(SignInError, match="auth.client_id"):
        await SignIn("s", s.url, store=store).start()
    s.clients["mine"] = {"redirect_uris": []}
    sign_in = SignIn(
        "s",
        s.url,
        AuthSettings.read({"client_id": "mine", "issuer": s.issuer}),
        store=store,
    )
    url = await sign_in.start()
    s.clients["mine"]["redirect_uris"] = [
        parse_qs(urlsplit(url).query)["redirect_uri"][0]
    ]
    waiting = asyncio.ensure_future(sign_in.wait())
    await s.browse(url)
    assert (await waiting).client_id == "mine"


async def test_a_second_sign_in_uses_the_client_again_and_another_issuer_never(
    server, store
):
    s = server()
    await signed_in(s, store)
    await signed_in(s, store)
    assert len(s.clients) == 1
    s.issuer_path, s.issuer = "/moved", s.origin + "/moved"
    made = await signed_in(s, store)
    assert len(s.clients) == 2 and made.issuer == s.issuer


async def test_the_address_may_be_pasted(server, store):
    s = server()
    sign_in = SignIn("s", s.url, store=store)
    back = s.approve(await sign_in.start())
    waiting = asyncio.ensure_future(sign_in.wait())
    await asyncio.sleep(0)
    sign_in.submit(f"  {back}\n")
    assert (await waiting).access_token


# ── answers that must not be believed ──


async def test_an_answer_with_another_state_is_refused_and_the_right_one_still_counts(
    server, store
):
    s = server()
    sign_in = SignIn("s", s.url, store=store)
    url = await sign_in.start()
    waiting = asyncio.ensure_future(sign_in.wait())
    for state in ("guess", None):
        assert (await s.browse(url, state=state)).status_code == 400
    assert not waiting.done() and "/auth/token" not in s.paths()
    good = s.approve(url)
    async with httpx.AsyncClient(trust_env=False) as c:
        assert (await c.get(good)).status_code == 200
    assert (await waiting).access_token


async def test_only_the_first_answer_counts(server, store):
    s = server()
    sign_in = SignIn("s", s.url, store=store)
    url = await sign_in.start()
    sign_in.submit(s.approve(url))
    with pytest.raises(SignInError, match="already"):
        sign_in.submit(s.approve(url))
    await sign_in.wait()


@pytest.mark.parametrize(
    "sends, iss",
    [(True, "https://evil.example"), (False, "https://evil.example"), (True, None)],
)
async def test_an_answer_of_another_authorization_server_is_not_exchanged(
    server, store, sends, iss
):
    s = server(sends_iss=sends)
    sign_in = SignIn("s", s.url, store=store)
    url = await sign_in.start()
    waiting = asyncio.ensure_future(sign_in.wait())
    await s.browse(url, iss=iss, error="access_denied", error_description="CLICK HERE")
    with pytest.raises(SignInError, match="another authorization server") as e:
        await waiting
    assert "CLICK" not in str(e.value) and "/auth/token" not in s.paths()
    assert store.load("s", s.url) is None


async def test_a_refusal_is_said_by_its_code_only(server, store):
    s = server()
    sign_in = SignIn("s", s.url, store=store)
    url = await sign_in.start()
    waiting = asyncio.ensure_future(sign_in.wait())
    await s.browse(
        url, code=None, error="access_denied", error_description="CLICK HERE"
    )
    with pytest.raises(SignInError, match=r"refused: access_denied$"):
        await waiting


async def test_nobody_signs_in(server, store, monkeypatch):
    monkeypatch.setattr(mcp_oauth, "_SIGN_IN_S", 0.1)
    s = server()
    sign_in = SignIn("s", s.url, store=store)
    url = await sign_in.start()
    with pytest.raises(SignInError, match="nobody"):
        await sign_in.wait()
    with pytest.raises(httpx.ConnectError):  # nothing listens any more
        await s.browse(url)


@pytest.mark.parametrize(
    "overrides, words",
    [
        ({"issuer": "https://honest.example"}, "another issuer"),
        ({"code_challenge_methods_supported": None}, "PKCE"),
        ({"code_challenge_methods_supported": ["plain"]}, "PKCE"),
        ({"token_endpoint": None}, "token_endpoint"),
        ({"registration_endpoint": "http://10.0.0.5/register"}, "not HTTPS"),
        ({"registration_endpoint": "https://10.0.0.5/register"}, "not allowed"),
        ({"registration_endpoint": "https://127.0.0.1:1/register"}, "not allowed"),
        ({"authorization_endpoint": "http://public.example/a"}, "not HTTPS"),
        ({"authorization_endpoint": "file:///etc/passwd"}, "not allowed"),
    ],
)
async def test_a_description_that_is_not_safe_ends_the_sign_in(
    server, store, overrides, words
):
    s = server(overrides=overrides)
    with pytest.raises(SignInError, match=words):
        await SignIn("s", s.url, store=store).start()
    assert "/auth/token" not in s.paths()


async def test_a_token_endpoint_inside_the_network_gets_no_code(server, store):
    s = server(overrides={"token_endpoint": "https://192.168.1.1/token"})
    sign_in = SignIn("s", s.url, store=store)
    url = await sign_in.start()
    waiting = asyncio.ensure_future(sign_in.wait())
    await s.browse(url)
    with pytest.raises(SignInError, match="not allowed"):
        await waiting


@pytest.mark.parametrize(
    "resource",
    ["https://other.example/mcp/plugin", "{origin}/mcp/other", "{origin}/mcp/plug"],
)
async def test_a_description_of_another_resource_is_not_used(server, store, resource):
    s = server()
    s.resource = resource.format(origin=s.origin)
    with pytest.raises(SignInError, match="another address"):
        await SignIn("s", s.url, store=store).start()


async def test_a_redirect_to_another_origin_is_not_followed(server, store, monkeypatch):
    s, other = server(), server()
    real = s.answer

    def answer(method, target, heads, body):
        if "oauth-authorization-server" in target:
            return 302, {"Location": other.origin + urlsplit(target).path}, None
        return real(method, target, heads, body)

    monkeypatch.setattr(s, "answer", answer)
    with pytest.raises(SignInError, match="redirects elsewhere"):
        await SignIn("s", s.url, store=store).start()
    assert not other.requests


async def test_an_endless_answer_is_cut(server, store, monkeypatch):
    monkeypatch.setattr(mcp_oauth, "_MAX_BYTES", 50)
    with pytest.raises(SignInError, match="too much"):
        await SignIn("s", server().url, store=store).start()


# ── keeping and renewing ──


async def test_the_file_is_the_owners_alone_and_holds_one_server(server, store):
    s = server()
    await signed_in(s, store)
    path = store.path("s", s.url)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    assert store.load("s", s.url + "/moved") is None and store.load("t", s.url) is None
    os.rename(path, store.path("t", s.url))  # nor by a renamed file
    assert store.load("t", s.url) is None


def age(store, s):
    made = store.load("s", s.url)
    made.expires_at = time.time() + 5
    store.save(made)


async def test_an_old_token_is_renewed_before_it_ends_once_for_all(server, store):
    s = server()
    first = await signed_in(s, store)
    age(store, s)
    s.token_delay = 0.1
    p = OAuthProvider("s", s.url, store)
    got = await asyncio.gather(*(p.headers() for _ in range(10)))
    assert len({h["Authorization"] for h in got}) == 1
    assert got[0]["Authorization"] != f"Bearer {first.access_token}"
    assert [b["grant_type"] for b in s.bodies("/auth/token")].count(
        "refresh_token"
    ) == 1


RENEW = """
import asyncio, sys
from yunshu_engine.mcp_oauth import OAuthProvider
print(asyncio.run(OAuthProvider("s", sys.argv[1]).headers())["Authorization"])
"""


async def test_two_processes_renew_once(server, store, tmp_path):
    s = server()
    await signed_in(s, store)
    age(store, s)
    s.token_delay = 0.5
    env = {
        **os.environ,
        "YUNSHU_HOME": str(tmp_path),
        "PYTHONPATH": os.pathsep.join(sys.path),
    }
    procs = [
        await asyncio.create_subprocess_exec(
            sys.executable, "-c", RENEW, s.url, stdout=asyncio.subprocess.PIPE, env=env
        )
        for _ in range(2)
    ]
    outs = {(await p.communicate())[0] for p in procs}
    assert len(outs) == 1 and b"Bearer access-" in next(iter(outs))
    assert len(s.bodies("/auth/token")) == 2  # the sign-in and one renewal


async def test_a_refused_token_is_renewed_and_the_request_goes_on(
    server, store, tmp_path
):
    s = server(lifetime=None)
    await signed_in(s, store)
    m = await pool(tmp_path, {"s": {"url": s.url}})
    try:
        await m.server("s").list_tools()
        s.access.clear()
        assert (await m.server("s").call_tool("who", {})).text == "done"
        assert m.get_stats()["servers"]["s"]["state"] == "connected"
    finally:
        await m.disconnect_all()


@pytest.mark.parametrize(
    "answer, kept", [((400, {"error": "invalid_grant"}), False), ((503, {}), True)]
)
async def test_only_a_final_refusal_forgets_the_tokens(server, store, answer, kept):
    s = server()
    await signed_in(s, store)
    s.token_answer = answer
    p = OAuthProvider("s", s.url, store)
    s.access.clear()
    assert not await p.refused(None)
    made = store.load("s", s.url)
    assert bool(made.refresh_token) == kept and made.client_id
    if not kept:
        assert await p.headers() == {}


async def test_a_renewed_token_is_kept_before_it_is_used(server, store, monkeypatch):
    s = server()
    await signed_in(s, store)
    age(store, s)

    def full(self, made):
        raise OSError("disk full")

    monkeypatch.setattr(TokenStore, "save", full)
    with pytest.raises(OSError):
        await OAuthProvider("s", s.url, store).headers()


# ── the pool ──


async def test_a_server_waits_for_the_sign_in_and_goes_on_by_itself(
    server, store, tmp_path, monkeypatch
):
    monkeypatch.setattr(mcp_client, "_SIGN_IN_LOOK_S", 0.05)
    s = server()
    m = await pool(tmp_path, {"s": {"url": s.url}})
    try:
        await until(lambda: m.get_stats()["servers"]["s"]["state"] == "auth_required")
        assert "yunshu mcp login s" in m.get_stats()["servers"]["s"]["reason"]
        with pytest.raises(MCPCallError, match="yunshu mcp login s"):
            await m.server("s").list_tools()
        await signed_in(s, store)
        await until(lambda: m.get_stats()["servers"]["s"]["state"] == "connected")
    finally:
        await m.disconnect_all()


async def test_a_missing_right_is_named_and_nothing_is_widened(server, store, tmp_path):
    s = server(needs=("write",))
    await signed_in(s, store, scopes=["read"])
    m = await pool(tmp_path, {"s": {"url": s.url}})
    try:
        with pytest.raises(MCPCallError, match="--scopes 'read write'"):
            await m.server("s").call_tool("who", {})
        assert len(s.bodies("/auth/token")) == 1
    finally:
        await m.disconnect_all()


async def test_a_fixed_header_wins(server, store, tmp_path):
    s = server()
    await signed_in(s, store)
    s.access["fixed"] = []
    m = await pool(
        tmp_path, {"s": {"url": s.url, "headers": {"authorization": "Bearer fixed"}}}
    )
    try:
        s.requests.clear()
        await m.server("s").list_tools()
        assert {h["authorization"] for _, _, h, _ in s.requests} == {"Bearer fixed"}
    finally:
        await m.disconnect_all()


async def test_no_secret_reaches_the_log_or_the_status(server, store, tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    s = server(methods=("client_secret_post",))
    sign_in = SignIn("s", s.url, store=store)
    url = await sign_in.start()
    back = s.approve(url)
    waiting = asyncio.ensure_future(sign_in.wait())
    async with httpx.AsyncClient(trust_env=False) as c:
        with caplog.at_level(logging.CRITICAL, logger="httpx"):  # this is the browser
            await c.get(back)
    made = await waiting
    m = await pool(tmp_path, {"s": {"url": s.url}})
    await m.server("s").list_tools()
    s.access.clear()
    s.token_answer = (400, {"error": "invalid_grant"})
    with pytest.raises(MCPCallError):
        await m.server("s").call_tool("who", {})
    said = caplog.text + json.dumps(m.get_stats())
    await m.disconnect_all()
    q = parse_qs(urlsplit(back).query)
    for secret in (
        made.access_token,
        made.refresh_token,
        made.client_secret,
        q["code"][0],
        q["state"][0],
    ):
        assert secret and secret not in said


@pytest.mark.parametrize(
    "auth, words",
    [
        ({"type": "oauth", "scope": "SECRET"}, "auth has no setting scope"),
        ({"type": "oauth", "scopes": [1]}, "auth.scopes"),
        ({"type": "oauth", "client_id": 5}, "auth.client_id"),
        ({"type": "oauth", "redirect_port": "SECRET"}, "auth.redirect_port"),
    ],
)
async def test_a_wrong_auth_object_is_named_without_its_value(auth, words):
    problem = parse_server("s", {"url": "https://x.example/mcp", "auth": auth}).problem
    assert words in problem and "SECRET" not in problem


@pytest.mark.parametrize(
    "header, found",
    [
        (None, {}),
        ('Basic realm="Bearer x"', {}),
        ("Bearer", {}),
        (
            'Bearer scope="a b", error=invalid_token',
            {"scope": "a b", "error": "invalid_token"},
        ),
        (
            'Digest qop="x", Bearer realm="a \\"b\\", c" , scope=r',
            {"realm": 'a "b", c', "scope": "r"},
        ),
    ],
)
async def test_challenges(header, found):
    assert parse_challenge(header) == found


async def test_pre_registered_credentials_require_their_issuer(server, store):
    s = server()
    sign_in = SignIn(
        "s",
        s.url,
        AuthSettings(client_id="registered", client_secret="private"),
        store=store,
    )
    try:
        with pytest.raises(SignInError, match="auth.issuer"):
            await sign_in.start()
        assert not s.bodies("/auth/register")
    finally:
        await sign_in.close()


@pytest.mark.parametrize("extra", ["&state=again", "&code=again", "&iss=again"])
async def test_duplicate_callback_parameters_do_not_consume_the_answer(
    server, store, extra
):
    s = server()
    flow = SignIn("s", s.url, store=store)
    back = s.approve(await flow.start())
    try:
        # Include the first issuer too, even when optional.
        if "iss=" in extra:
            back += "&iss=" + s.issuer
        with pytest.raises(SignInError, match="duplicate"):
            flow.submit(back + extra)
        assert not flow._answer.done()
        flow.submit(s.approve(flow.url))
        assert (await flow.wait()).access_token
    finally:
        await flow.close()


async def test_pasted_callback_must_be_the_registered_address(server, store):
    s = server()
    flow = SignIn("s", s.url, store=store)
    back = s.approve(await flow.start())
    try:
        for address in (
            "https://other.example/callback?",
            back.split("?")[0] + "/other?",
            back.split("?")[0] + "?#fragment",
        ):
            with pytest.raises(SignInError, match="address"):
                flow.submit(address + back.split("?", 1)[1])
        assert not flow._answer.done()
    finally:
        await flow.close()


async def test_a_late_callback_is_refused_before_exchange(server, store):
    s = server()
    flow = SignIn("s", s.url, store=store)
    back = s.approve(await flow.start())
    flow._deadline = asyncio.get_running_loop().time() - 1
    try:
        with pytest.raises(SignInError, match="expired"):
            flow.submit(back)
        assert "/auth/token" not in s.paths()
    finally:
        await flow.close()


async def test_callback_listener_refuses_a_foreign_host(server, store):
    s = server()
    flow = SignIn("s", s.url, store=store)
    back = s.approve(await flow.start())
    try:
        async with httpx.AsyncClient(trust_env=False) as client:
            response = await client.get(back, headers={"Host": "foreign.example"})
        assert response.status_code == 400
        assert not flow._answer.done()
    finally:
        await flow.close()


async def test_waiting_sign_in_keeps_its_id(server, store):
    s = server()
    flow = SignIn("s", s.url, store=store)
    await flow.start()
    await flow.put_aside()
    resumed = await SignIn.resume("s", s.url, store)
    assert resumed.id == flow.id


async def test_sign_out_cancels_an_unfinished_sign_in(server, store):
    s = server()
    flow = SignIn("s", s.url, store=store)
    back = s.approve(await flow.start())
    await sign_out("s", s.url, store)
    flow.submit(back)
    try:
        with pytest.raises(SignInError, match="no longer waiting"):
            await flow.wait()
        assert not s.bodies("/auth/token") and store.load("s", s.url) is None
    finally:
        await flow.close()


async def test_two_resumers_exchange_only_once(server, store):
    s = server()
    flow = SignIn("s", s.url, store=store)
    back = s.approve(await flow.start())
    await flow.put_aside()
    one, two = (
        await SignIn.resume("s", s.url, store),
        await SignIn.resume("s", s.url, store),
    )
    one.submit(back)
    two.submit(back)
    outcomes = await asyncio.gather(one.wait(), two.wait(), return_exceptions=True)
    assert sum(isinstance(x, SignInError) for x in outcomes) == 1
    assert len(s.bodies("/auth/token")) == 1


async def test_waiting_sign_in_does_not_gain_time_when_the_wall_clock_goes_back(
    server, store, monkeypatch
):
    s = server()
    flow = SignIn("s", s.url, store=store)
    await flow.start()
    await flow.put_aside()
    before = time.time()
    monkeypatch.setattr(mcp_oauth.time, "time", lambda: before - 3600)
    with pytest.raises(SignInError, match="ten minutes"):
        await SignIn.resume("s", s.url, store)


async def test_cancelling_a_lock_waiter_does_not_take_the_lock_later(store):
    async def acquire():
        async with store.lock("s", "https://example.test/mcp"):
            return True

    async with store.lock("s", "https://example.test/mcp"):
        waiting = asyncio.create_task(acquire())
        await asyncio.sleep(0.01)
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting
    assert await asyncio.wait_for(acquire(), 1)


async def test_disk_full_while_starting_closes_the_callback_listener(
    server, store, monkeypatch
):
    s = server()
    flow = SignIn("s", s.url, store=store)

    def full(*args):
        raise OSError("disk full")

    monkeypatch.setattr(store, "save_waiting", full)
    with pytest.raises(OSError):
        await flow.start()
    assert not flow._servers
    assert not store.waiting("s", s.url).exists()


async def test_a_cancelled_old_attempt_cannot_cancel_a_new_one(server, store):
    s = server()
    first, second = SignIn("s", s.url, store=store), SignIn("s", s.url, store=store)
    await first.start()
    try:
        await second.start()
        await first.cancel()
        assert (await SignIn.resume("s", s.url, store)).id == second.id
    finally:
        await first.close()
        await second.cancel()
        await second.close()


async def test_full_disk_does_not_publish_a_rotated_token_from_memory(
    server, store, monkeypatch
):
    s = server()
    before = await signed_in(s, store)
    age(store, s)
    p = OAuthProvider("s", s.url, store)

    def full(*args):
        raise OSError("disk full")

    monkeypatch.setattr(store, "save", full)
    with pytest.raises(OSError):
        await p.headers()
    assert p._made is None or p._made.access_token == before.access_token
    assert store.load("s", s.url).access_token == before.access_token


@pytest.mark.parametrize("code", ["invalid_client", "unauthorized_client"])
async def test_only_invalid_grant_clears_refresh_credentials(server, store, code):
    s = server()
    before = await signed_in(s, store)
    s.token_answer = (400, {"error": code})
    assert not await OAuthProvider("s", s.url, store).refused(None)
    assert store.load("s", s.url) == before


async def test_an_expired_token_without_refresh_is_not_sent(server, store):
    s = server()
    made = await signed_in(s, store)
    made.refresh_token, made.expires_at = "", time.time() - 1
    store.save(made)
    assert await OAuthProvider("s", s.url, store).headers() == {}


async def test_a_token_does_not_gain_lifetime_when_the_wall_clock_goes_back(
    server, store, monkeypatch
):
    s = server()
    made = await signed_in(s, store)
    now = time.time()
    monkeypatch.setattr(mcp_oauth.time, "time", lambda: now - 3600)
    assert not made.usable(time.time())


@pytest.mark.parametrize("lasts", [float("inf"), float("nan"), -1, "nonsense"])
async def test_invalid_expiry_never_creates_an_unbounded_token(server, store, lasts):
    s = server()
    s.token_answer = (200, {"access_token": "fake", "expires_in": lasts})
    with pytest.raises(SignInError, match="expiry"):
        await signed_in(s, store)
    assert store.load("s", s.url) is None


async def test_refresh_finishes_before_sign_out_deletes_and_revokes_the_latest_pair(
    server, store
):
    s = server()
    await signed_in(s, store)
    age(store, s)
    s.token_delay = 0.05
    refreshing = asyncio.create_task(OAuthProvider("s", s.url, store).headers())
    await until(lambda: len(s.bodies("/auth/token")) == 2)
    await asyncio.wait_for(sign_out("s", s.url, store), 2)
    await refreshing
    assert store.load("s", s.url) is None
    assert not s.access or set(s.access) <= set(s.revoked) | {"access-3"}
    assert "refresh-6" in s.revoked and "access-5" in s.revoked


async def test_remote_endpoint_addresses_are_absent_from_errors_and_protocol_logs(
    server, caplog, monkeypatch
):
    s = server()
    caplog.set_level(logging.DEBUG)
    monkeypatch.setattr(
        s,
        "answer",
        lambda *args: (302, {"Location": "https://elsewhere.example/"}, None),
    )
    with pytest.raises(SignInError) as caught:
        await mcp_oauth._send(
            "GET", s.origin + "/PRIVATE_PATH?key=PRIVATE_QUERY", s.url
        )
    assert "PRIVATE" not in str(caught.value) + caplog.text


async def test_unrecognized_remote_error_words_are_not_displayed(server, store):
    s = server()
    flow = SignIn("s", s.url, store=store)
    await flow.start()
    flow.submit(s.approve(flow.url, error="UNTRUSTED_REMOTE_WORD"))
    with pytest.raises(SignInError) as caught:
        await flow.wait()
    assert "UNTRUSTED" not in str(caught.value)


async def test_scope_guidance_quotes_shell_metacharacters(server, store, tmp_path):
    import shlex

    s = server(needs=("$(printf${IFS}surprise)",))
    await signed_in(s, store)
    m = await pool(tmp_path, {"s": {"url": s.url}})
    try:
        with pytest.raises(MCPCallError):
            await m.server("s").call_tool("who", {})
        reason = m.get_stats()["servers"]["s"]["reason"]
        assert "'read write $(printf${IFS}surprise)'" in reason
        assert (
            shlex.split(reason.split(": ", 1)[1])[-1]
            == "read write $(printf${IFS}surprise)"
        )
    finally:
        await m.disconnect_all()


async def test_private_protocol_logging_leaves_other_tasks_and_filters_alone(caplog):
    from yunshu_engine.private_http import private_http

    caplog.set_level(logging.DEBUG)
    log = logging.getLogger("httpx")
    before = list(log.filters)
    go = asyncio.Event()

    async def elsewhere():
        await go.wait()
        log.info("other task visible")

    other = asyncio.create_task(elsewhere())
    async with private_http():
        go.set()
        await other
        log.info("private request hidden")
    log.info("after visible")
    assert log.filters == before
    assert "other task visible" in caplog.text and "after visible" in caplog.text
    assert "private request hidden" not in caplog.text


async def test_public_same_origin_http_is_not_an_authorization_channel(monkeypatch):
    from yunshu_engine.netguard import Target

    async def resolved(url, *, allow_private):
        return Target(url, "public.example", 80, "http", "93.184.216.34")

    monkeypatch.setattr(mcp_oauth, "resolve_target", resolved)
    with pytest.raises(SignInError, match="HTTPS"):
        await mcp_oauth._allowed(
            "http://public.example/token", "http://public.example/mcp"
        )


async def test_a_document_cannot_expand_the_configured_private_origin(server):
    s, other = server(), server()
    target = await mcp_oauth._allowed(s.origin + "/token", s.url)
    assert target.ip == "127.0.0.1"
    with pytest.raises(SignInError):
        await mcp_oauth._allowed(other.origin + "/token", s.url)
    assert not other.requests


async def test_resource_identifiers_may_not_have_fragments(server, store):
    s = server()
    s.resource += "#wrong"
    with pytest.raises(SignInError, match="another address"):
        await SignIn("s", s.url, store=store).start()


@pytest.mark.parametrize(
    "parameter",
    [
        "scope=write",
        "state=other",
        "client_id=other",
        "redirect_uri=https://other.example",
    ],
)
async def test_authorization_endpoint_cannot_override_the_selected_parameters(
    server, store, parameter
):
    s = server()
    s.overrides["authorization_endpoint"] = s.issuer + "/authorize?" + parameter
    flow = SignIn("s", s.url, scopes=["read"], store=store)
    try:
        with pytest.raises(SignInError, match="parameters"):
            await flow.start()
    finally:
        await flow.close()


async def test_a_provider_refuses_credentials_from_a_different_pinned_issuer(
    server, store
):
    s = server()
    await signed_in(s, store)
    assert (
        await OAuthProvider("s", s.url, store, issuer=s.issuer + "/changed").headers()
        == {}
    )


async def test_same_origin_is_not_permission_for_public_dns_to_turn_private(
    monkeypatch,
):
    from yunshu_engine.netguard import Target, UrlNotAllowedError

    async def rebound(url, *, allow_private):
        if not allow_private:
            raise UrlNotAllowedError("private answer")
        return Target(url, "public.example", 443, "https", "127.0.0.1")

    monkeypatch.setattr(mcp_oauth, "resolve_target", rebound)
    with pytest.raises(SignInError, match="not allowed"):
        await mcp_oauth._allowed(
            "https://public.example/token", "https://public.example/mcp"
        )


async def test_an_operator_configured_private_dns_origin_can_still_sign_in_and_revoke(
    server, store, monkeypatch
):
    from yunshu_engine import mcp_connection
    from yunshu_engine.netguard import Target, UrlNotAllowedError

    s = server()
    s.origin = s.origin.replace("127.0.0.1", "configured.lan")
    s.url, s.issuer = s.origin + "/mcp/plugin", s.origin + "/auth"
    s.resource = s.url
    real = mcp_oauth.resolve_target

    async def resolved(url, *, allow_private):
        parts = urlsplit(url)
        if parts.hostname == "configured.lan":
            if not allow_private:
                raise UrlNotAllowedError("private")
            return Target(url, "configured.lan", parts.port, "http", "127.0.0.1")
        return await real(url, allow_private=allow_private)

    monkeypatch.setattr(mcp_oauth, "resolve_target", resolved)
    monkeypatch.setattr(mcp_connection, "resolve_target", resolved)
    made = await signed_in(s, store)
    assert made.private_origin is True
    assert await sign_out("s", s.url, store) is True


async def test_a_public_origin_cannot_turn_private_during_refresh(
    server, store, monkeypatch
):
    s = server()
    made = await signed_in(s, store)
    made.private_origin = False
    made.expires_at = time.time() - 1
    store.save(made)
    assert await OAuthProvider("s", s.url, store).headers() == {}
    assert len(s.bodies("/auth/token")) == 1


async def test_remote_scope_guidance_cannot_inject_terminal_controls(store, caplog):
    conn = mcp_client.MCPServerConnection(
        parse_server("s", {"url": "https://example.test/mcp"})
    )
    error = mcp_oauth.McpError(
        "refused",
        status=403,
        www_authenticate='Bearer error="insufficient_scope", scope="read\x1b[31m"',
    )
    conn._refused(error)
    assert "\x1b" not in conn.reason + caplog.text


def test_a_restart_of_the_mac_or_a_corrected_clock_does_not_end_a_sign_in(monkeypatch):
    now = time.time()
    made = Credentials(
        "s",
        "https://x.example/mcp",
        access_token="t",
        expires_at=now + 1000,
        issued_at=now,
        issued_steady=time.monotonic() + 10_000,  # the Mac ran longer before
        lifetime_s=1000,
    )
    assert made.usable(now) and made.usable(now - 5)
    assert not made.usable(now + 1001) and not made.usable(now - 3600)


@pytest.mark.parametrize("supported", [False, True])
@pytest.mark.parametrize("host", ["127.0.0.1", "localhost"])
async def test_client_metadata_document_precedes_dynamic_registration(
    server, store, monkeypatch, supported, host
):
    metadata_url = "https://client.example/oauth/client.json"
    s = server(
        takes_host=host, overrides={"client_id_metadata_document_supported": supported}
    )
    real_send = mcp_oauth._send
    documents = []

    async def send(method, url, server_url, **kw):
        if url == metadata_url:
            documents.append(url)
            return 200, {
                "client_id": url,
                "client_name": "Yunshu",
                "redirect_uris": [f"http://{host}:32879/callback"],
            }
        return await real_send(method, url, server_url, **kw)

    monkeypatch.setattr(mcp_oauth, "_send", send)
    settings = AuthSettings.read(
        {"client_metadata_url": metadata_url, "redirect_port": 32879}
    )
    sign_in = SignIn("s", s.url, store=store, settings=settings)
    try:
        url = await sign_in.start()
        query = {k: v[0] for k, v in parse_qs(urlsplit(url).query).items()}
        cid = query["client_id"]
        if supported:
            assert cid == metadata_url
            assert documents == [metadata_url] * (2 if host == "localhost" else 1)
            assert urlsplit(query["redirect_uri"]).hostname == host
            assert s.issuer_path + "/register" not in s.paths()
            # The fake authorization server accepts the same hosted public-client document.
            s.clients[cid] = {
                "client_id": cid,
                "redirect_uris": [query["redirect_uri"]],
            }
        else:
            assert cid.startswith("client-") and documents == []
            assert s.issuer_path + "/register" in s.paths()
        waiting = asyncio.create_task(sign_in.wait())
        assert (await s.browse(url)).status_code == 200
        made = await waiting
        assert made.client_id == cid and made.access_token
    finally:
        await sign_in.close()


@pytest.mark.parametrize(
    "change",
    [
        {"client_id": "https://other.example/client.json"},
        {"client_name": ""},
        {"redirect_uris": []},
        {"token_endpoint_auth_method": "client_secret_post"},
    ],
)
async def test_invalid_client_metadata_is_refused_without_registering(
    server, store, monkeypatch, change
):
    metadata_url = "https://client.example/oauth/client.json"
    s = server(overrides={"client_id_metadata_document_supported": True})
    real_send = mcp_oauth._send

    async def send(method, url, server_url, **kw):
        if url == metadata_url:
            return 200, {
                "client_id": url,
                "client_name": "Yunshu",
                "redirect_uris": ["http://127.0.0.1:32879/callback"],
                **change,
            }
        return await real_send(method, url, server_url, **kw)

    monkeypatch.setattr(mcp_oauth, "_send", send)
    sign_in = SignIn(
        "s",
        s.url,
        store=store,
        settings=AuthSettings.read(
            {"client_metadata_url": metadata_url, "redirect_port": 32879}
        ),
    )
    with pytest.raises(SignInError, match="Client ID Metadata Document"):
        await sign_in.start()
    assert s.issuer_path + "/register" not in s.paths()


@pytest.mark.parametrize(
    "url",
    [
        "http://client.example/client.json",
        "https://client.example",
        "https://user@client.example/client.json",
        "https://client.example/client.json#fragment",
    ],
)
async def test_client_metadata_url_must_identify_an_https_document(url):
    with pytest.raises(ValueError, match="client_metadata_url"):
        AuthSettings.read({"client_metadata_url": url, "redirect_port": 32879})


async def test_client_metadata_callback_has_a_fixed_port():
    with pytest.raises(ValueError, match="redirect_port"):
        AuthSettings.read({"client_metadata_url": "https://client.example/client.json"})
