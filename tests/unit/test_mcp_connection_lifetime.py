"""An MCP connection that lives for days: versions, sessions, credentials and addresses may all change under it, and a
tool with side effects is never run twice."""

import json

import httpx
import pytest

from tests.support.mcp_http import Answer, ScriptedMcp, error, ok, plain_server
from yunshu_engine import mcp_connection
from yunshu_engine.mcp_connection import (
    McpConnection,
    McpError,
    header_value,
    mirrored_params,
)

pytestmark = pytest.mark.asyncio
MODERN = "2026-07-28"


@pytest.fixture
def serve():
    made = []

    def start(answer):
        made.append(ScriptedMcp(answer))
        return made[-1]

    yield start
    for s in made:
        s.stop()


def connection(server, **kw):
    return McpConnection(server.url, allow_private=True, **{"timeout": 5, **kw})


# ── versions ──


@pytest.mark.parametrize("version", ["2025-11-25", "2025-06-18"])
async def test_the_agreed_version_goes_with_every_later_request(serve, version):
    s = serve(plain_server(version=version))
    async with connection(s) as c:
        await c.list_tools()
    assert c.version == version
    assert "mcp-protocol-version" not in s.of("initialize")[0][0]
    for method in ("notifications/initialized", "tools/list", "DELETE"):
        assert s.of(method)[0][0]["mcp-protocol-version"] == version


async def test_an_old_version_gets_no_version_header(serve):
    s = serve(plain_server(version="2025-03-26"))
    async with connection(s) as c:
        await c.list_tools()
    assert "mcp-protocol-version" not in s.of("tools/list")[0][0]


async def test_an_unknown_version_is_an_error_that_names_it(serve):
    s = serve(plain_server(version="2031-01-01"))
    with pytest.raises(McpError, match="2031-01-01"):
        await connection(s).connect()
    assert "tools/list" not in s.methods()


def modern_server(refusal=None, versions=(MODERN,), schema=None):
    def answer(method, headers, msg):
        if method == "initialize":
            return (
                refusal(msg) if refusal else error(msg, -32602, "no _meta", status=400)
            )
        meta = msg["params"]["_meta"]
        if meta["io.modelcontextprotocol/protocolVersion"] not in versions:
            data = {"supported": list(versions)}
            return error(msg, -32022, "Unsupported", data, status=400)
        if method == "server/discover":
            return ok(
                msg, {"supportedVersions": list(versions), "resultType": "complete"}
            )
        if method == "tools/list":
            tool = {"name": "sql", "inputSchema": schema or {"type": "object"}}
            return ok(msg, {"tools": [tool], "ttlMs": 60000, "resultType": "complete"})
        return ok(msg, {"content": [], "resultType": "complete"})

    return answer


@pytest.mark.parametrize(
    "refusal",
    [
        None,
        lambda m: error(m, -32601, "Method not found", status=404),
        lambda m: error(m, -32020, "Header mismatch", status=400),
    ],
)
async def test_a_server_without_handshake_is_spoken_to_its_way(serve, refusal):
    s = serve(modern_server(refusal))
    async with connection(s) as c:
        await c.list_tools()
        await c.call_tool("sql", {"q": 1})
    assert c.version == MODERN and c.tools_fresh_s == 60
    heads, msg = s.of("tools/call")[0]
    assert heads["mcp-protocol-version"] == MODERN
    assert (heads["mcp-method"], heads["mcp-name"]) == ("tools/call", "sql")
    assert "mcp-session-id" not in heads
    meta = msg["params"]["_meta"]
    assert meta["io.modelcontextprotocol/protocolVersion"] == MODERN
    assert meta["io.modelcontextprotocol/clientCapabilities"] == {}
    assert "GET" not in s.methods() and "DELETE" not in s.methods()


async def test_only_newer_versions_than_ours_is_an_error_that_names_them(serve):
    s = serve(modern_server(versions=("2030-05-05",)))
    with pytest.raises(McpError, match="2030-05-05"):
        await connection(s).connect()


async def test_a_refusal_that_is_no_other_version_stays_the_error(serve):
    s = serve(lambda m, h, msg: error(msg, -32000, "closed for today", status=400))
    with pytest.raises(McpError, match="closed for today"):
        await connection(s).connect()


async def test_a_request_for_more_input_is_an_error(serve):
    base = modern_server()

    def answer(method, headers, msg):
        if method == "tools/call":
            return ok(msg, {"resultType": "input_required", "inputRequests": {}})
        return base(method, headers, msg)

    async with connection(serve(answer)) as c:
        with pytest.raises(McpError, match="further input"):
            await c.call_tool("sql", {})


SCHEMA = {
    "type": "object",
    "properties": {
        "region": {"type": "string", "x-mcp-header": "Region"},
        "deep": {
            "type": "object",
            "properties": {"dry": {"type": "boolean", "x-mcp-header": "Dry"}},
        },
    },
}


async def test_marked_parameters_are_mirrored_into_headers(serve):
    s = serve(modern_server(schema=SCHEMA))
    async with connection(s) as c:
        await c.list_tools()
        await c.call_tool("sql", {"region": "台北", "deep": {"dry": True}})
        await c.call_tool("sql", {"region": None})
    first, second = (h for h, _ in s.of("tools/call"))
    assert first["mcp-param-region"] == header_value("台北")
    assert first["mcp-param-dry"] == "true"
    assert not [k for k in second if k.startswith("mcp-param")]


async def test_a_changed_mark_is_read_again_and_the_call_repeated_once(serve):
    base = modern_server()
    fresh = modern_server(schema=SCHEMA)
    lists = []

    def answer(method, headers, msg):
        if method == "tools/list":
            lists.append(1)
            return (fresh if len(lists) > 1 else base)(method, headers, msg)
        if method == "tools/call" and "mcp-param-region" not in headers:
            return error(msg, -32020, "Header mismatch", status=400)
        return base(method, headers, msg)

    s = serve(answer)
    async with connection(s) as c:
        await c.list_tools()
        await c.call_tool("sql", {"region": "tw"})
    assert len(s.of("tools/call")) == 2


@pytest.mark.parametrize(
    "schema",
    [
        {"properties": {"a": {"type": "number", "x-mcp-header": "A"}}},
        {"properties": {"a": {"type": "string", "x-mcp-header": "a b"}}},
        {
            "properties": {
                "a": {"type": "string", "x-mcp-header": "X"},
                "b": {"type": "string", "x-mcp-header": "x"},
            }
        },
        {
            "properties": {
                "a": {"type": "array", "items": {"type": "string", "x-mcp-header": "A"}}
            }
        },
    ],
)
async def test_a_tool_with_a_wrong_mark_is_not_offered(serve, schema):
    with pytest.raises(ValueError):
        mirrored_params(schema)
    async with connection(serve(modern_server(schema=schema))) as c:
        assert await c.list_tools() == []


async def test_a_property_named_like_the_mark_is_no_mark():
    assert mirrored_params({"properties": {"x-mcp-header": {"type": "string"}}}) == {}


@pytest.mark.parametrize(
    "value, sent",
    [
        ("us-west1", "us-west1"),
        ("Hello, 世界", "=?base64?SGVsbG8sIOS4lueVjA==?="),
        (" padded ", "=?base64?IHBhZGRlZCA=?="),
        ("line1\nline2", "=?base64?bGluZTEKbGluZTI=?="),
        ("=?base64?literal?=", "=?base64?PT9iYXNlNjQ/bGl0ZXJhbD89?="),
        (-7, "-7"),
        (True, "true"),
    ],
)
async def test_header_values_are_the_specifications(value, sent):
    assert header_value(value) == sent


# ── sessions ──


def forgetful(after: int, sticky=False):
    """A server that forgets the first session after ``after`` requests."""
    sids, count = iter(("a", "b", "c", "d")), []
    base = plain_server(sid=None)

    def answer(method, headers, msg):
        if method == "initialize":
            count.clear()
            return ok(
                msg,
                {"protocolVersion": "2025-06-18"},
                headers={"Mcp-Session-Id": next(sids)},
            )
        if method in ("tools/list", "tools/call"):
            count.append(1)
            if len(count) > after and (sticky or headers["mcp-session-id"] == "a"):
                return Answer(status=404)
        return base(method, headers, msg)

    return answer


async def test_a_forgotten_session_is_opened_again(serve):
    s = serve(forgetful(1))
    async with connection(s) as c:
        await c.list_tools()
        assert (await c.call_tool("echo", {})).text == "echo"
    assert len(s.of("initialize")) == 2
    assert [h["mcp-session-id"] for h, _ in s.of("tools/call")] == ["a", "b"]


async def test_many_requests_open_one_new_session(serve):
    import asyncio

    s = serve(forgetful(0))
    async with connection(s) as c:
        await asyncio.gather(*(c.call_tool("echo", {}) for _ in range(8)))
    assert len(s.of("initialize")) == 2


async def test_a_session_that_never_lasts_is_an_error_not_a_loop(serve):
    s = serve(forgetful(0, sticky=True))
    async with connection(s) as c:
        with pytest.raises(McpError, match="404"):
            await c.call_tool("echo", {})
    assert len(s.of("tools/call")) == 2


# ── credentials ──


class Tokens:
    def __init__(self, *tokens, renews=True):
        self.tokens, self.renews, self.asked = list(tokens), renews, []

    async def headers(self):
        return {"Authorization": f"Bearer {self.tokens[0]}"}

    async def refused(self, error):
        self.asked.append(error)
        if self.renews and len(self.tokens) > 1:
            self.tokens.pop(0)
            return True
        return False


def guarded(token):
    base = plain_server()

    def answer(method, headers, msg):
        if headers.get("authorization") != f"Bearer {token[0]}":
            return Answer(
                status=401, headers={"WWW-Authenticate": 'Bearer scope="read"'}
            )
        return base(method, headers, msg)

    return answer


async def test_a_renewed_token_is_used_at_once_and_everywhere(serve):
    now = ["old"]
    s = serve(guarded(now))
    auth = Tokens("old", "new")
    async with connection(s, auth=auth) as c:
        await c.list_tools()
        now[0] = "new"
        assert (await c.call_tool("echo", {})).text == "echo"
    assert (
        len(auth.asked) == 1 and auth.asked[0].www_authenticate == 'Bearer scope="read"'
    )
    assert s.of("DELETE")[0][0]["authorization"] == "Bearer new"


async def test_a_refusal_keeps_what_the_server_asks_for(serve):
    s = serve(guarded(["x"]))
    with pytest.raises(McpError) as e:
        await connection(s, auth=Tokens("a", renews=False)).connect()
    assert (e.value.status, e.value.www_authenticate) == (401, 'Bearer scope="read"')
    assert s.methods() == ["initialize"]


async def test_a_token_that_is_refused_again_ends_it(serve):
    s = serve(guarded(["never"]))
    with pytest.raises(McpError, match="401"):
        await connection(s, auth=Tokens("a", "b", "c")).connect()
    assert len(s.of("initialize")) == 2


async def test_the_old_transport_sends_the_token_on_its_stream(serve):
    def answer(method, headers, msg):
        return Answer(status=405 if method == "initialize" else 401)

    s = serve(answer)
    with pytest.raises(McpError) as e:
        await connection(s, auth=Tokens("t", renews=False)).connect()
    assert e.value.status == 401
    assert s.of("GET")[0][0]["authorization"] == "Bearer t"


# ── a call is run once ──


@pytest.mark.parametrize(
    "answer",
    [
        Answer(status=502),
        Answer(sse=": nothing\n\n"),
    ],
)
async def test_a_call_without_an_answer_is_not_repeated_and_says_so(serve, answer):
    base = plain_server()
    s = serve(lambda m, h, msg: answer if m == "tools/call" else base(m, h, msg))
    async with connection(s) as c:
        with pytest.raises(McpError, match="not known") as e:
            await c.call_tool("pay", {})
    assert e.value.uncertain and len(s.of("tools/call")) == 1


async def test_a_slow_call_is_not_repeated_and_says_so(serve):
    import time

    base = plain_server()

    def answer(method, headers, msg):
        if method == "tools/call":
            time.sleep(1.2)
        return base(method, headers, msg)

    s = serve(answer)
    async with connection(s, timeout=0.6) as c:
        with pytest.raises(McpError, match="timed out.*not known"):
            await c.call_tool("pay", {})
    assert len(s.of("tools/call")) == 1


async def test_an_error_of_the_tool_is_certain(serve):
    base = plain_server()
    s = serve(
        lambda m, h, msg: (
            error(msg, -32602, "bad") if m == "tools/call" else base(m, h, msg)
        )
    )
    async with connection(s) as c:
        with pytest.raises(McpError, match="^bad$") as e:
            await c.call_tool("pay", {})
    assert not e.value.uncertain


async def test_a_dead_address_is_looked_up_again(serve, monkeypatch):
    s = serve(plain_server())
    async with connection(s) as c:
        await c.list_tools()
        real, tried = c._http().stream, []

        def stream(method, url, **kw):
            tried.append(url)
            if len(tried) == 1:
                raise httpx.ConnectError("moved")
            return real(method, url, **kw)

        looked = []
        resolve = mcp_connection.resolve_target

        async def resolving(url, **kw):
            looked.append(url)
            return await resolve(url, **kw)

        monkeypatch.setattr(mcp_connection, "resolve_target", resolving)
        monkeypatch.setattr(c._http(), "stream", stream)
        assert (await c.call_tool("echo", {})).text == "echo"
        monkeypatch.undo()
    assert len(tried) == 2 and looked == [s.url]


# ── streams ──


async def test_a_stream_the_server_ends_early_is_resumed(serve):
    base = plain_server(version="2025-11-25")
    ids = []

    def answer(method, headers, msg):
        if method == "tools/call":
            ids.append(msg["id"])
            return Answer(sse="id: e1\nretry: 10\ndata:\n\n")
        if method == "GET":
            assert headers["last-event-id"] == "e1"
            reply = {"jsonrpc": "2.0", "id": ids[0], "result": {"content": []}}
            return Answer(sse=f"id: e2\ndata: {json.dumps(reply)}\n\n")
        return base(method, headers, msg)

    s = serve(answer)
    async with connection(s) as c:
        assert (await c.call_tool("echo", {})).content == []
    assert len(s.of("tools/call")) == 1


async def test_a_servers_own_messages_beside_the_answer(serve):
    base = plain_server()

    def answer(method, headers, msg):
        if method == "tools/call":
            side = [
                {"jsonrpc": "2.0", "id": msg["id"], "method": "ping"},
                {"jsonrpc": "2.0", "id": "x", "method": "sampling/createMessage"},
                {"jsonrpc": "2.0", "method": "notifications/tools/list_changed"},
                {"jsonrpc": "2.0", "id": msg["id"], "result": {"content": []}},
            ]
            return Answer(sse="".join(f"data: {json.dumps(m)}\n\n" for m in side))
        return base(method, headers, msg)

    s = serve(answer)
    async with connection(s) as c:
        await c.call_tool("echo", {})
        assert c.tools_changed
        await c.list_tools()
        assert not c.tools_changed
    pong, refused = (m for _, m in s.of("reply"))
    assert pong["result"] == {} and refused["error"]["code"] == -32601
