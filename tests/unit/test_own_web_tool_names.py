"""A page asked for under a name nobody declared, while the server runs its own web tool.

After a search Qwen4 wrote ``web_open_url`` for a page: the call was dropped as undeclared, and its markup became the
answer the person read (seen while pictures for the README were taken, 12-31)."""

import json

import pytest

from tests.support.tool_scaling_cases import scaling_format
from yunshu_engine.tool_call_streamer import ToolCallStreamer
from yunshu_engine.tool_format import fallback_formats, own_web_tool
from yunshu_gateway.server_tools.runtime import (
    RESPONSES_WEB_SCHEMA,
    WEB_FETCH_SCHEMA,
    WEB_SEARCH_SCHEMA,
    ServerToolDef,
    offer_own_web_tool,
)

QWEN = scaling_format("qwen3_coder")
URL = "https://en.wikipedia.org/wiki/Event_Horizon_Telescope"


def written(name, key="url", value=URL, more=""):
    return (
        f"<tool_call>\n<function={name}>\n<parameter={key}>\n{value}\n</parameter>\n{more}"
        "</function>\n</tool_call>"
    )


def tool(name, schema):
    return {"type": "function", "function": {"name": name, "parameters": schema}}


def read(text, tools):
    streamer = ToolCallStreamer((QWEN, *fallback_formats()), tools=tools)
    out = []
    for i in range(0, len(text), 7):
        out += streamer.process_token(text[i : i + 7])
    out += streamer.flush()
    calls = [o.tool_call for o in out if getattr(o, "tool_call", None)] + [
        o.tool_call_end for o in out if getattr(o, "tool_call_end", None)
    ]
    return calls, "".join(o.text or "" for o in out)


@pytest.fixture(autouse=True)
def none_set():
    token = own_web_tool.set(None)
    yield
    own_web_tool.reset(token)


RESPONSES = {
    "web_search": ServerToolDef("web_search", "web_search", "", RESPONSES_WEB_SCHEMA)
}


@pytest.mark.parametrize("name", ["web_open_url", "open_url", "fetch_page", "browse"])
def test_the_page_is_opened_with_the_servers_own_tool(name):
    tools = [tool("web_search", RESPONSES_WEB_SCHEMA)]
    offer_own_web_tool(RESPONSES, tools)
    calls, text = read(written(name), tools)
    assert [c.name for c in calls] == ["web_search"], text
    assert json.loads(calls[0].arguments) == {"action": "open_page", "url": URL}
    assert not text.strip()


def test_messages_opens_it_with_web_fetch_and_not_with_a_search():
    defs = {
        "web_search": ServerToolDef("web_search", "web_search", "", WEB_SEARCH_SCHEMA),
        "web_fetch": ServerToolDef("web_fetch", "web_fetch", "", WEB_FETCH_SCHEMA),
    }
    tools = [tool("web_search", WEB_SEARCH_SCHEMA), tool("web_fetch", WEB_FETCH_SCHEMA)]
    offer_own_web_tool(defs, tools)
    calls, _ = read(written("web_open_url"), tools)
    assert [(c.name, json.loads(c.arguments)) for c in calls] == [
        ("web_fetch", {"url": URL})
    ]
    only_search = tools[:1]
    offer_own_web_tool(defs, only_search)
    assert read(written("web_open_url"), only_search)[0] == []


@pytest.mark.parametrize(
    "text",
    [
        written("delete_page"),  # not a word for opening
        written("open_file", "path", "/etc/hosts"),  # not a web address
        written("open_url", more="<parameter=mode>\nraw\n</parameter>\n"),
    ],
)
def test_nothing_else_is_taken_for_a_page(text):
    tools = [tool("web_search", RESPONSES_WEB_SCHEMA)]
    offer_own_web_tool(RESPONSES, tools)
    assert read(text, tools)[0] == []


def test_a_clients_own_tools_are_never_renamed():
    tools = [
        tool("web_search", RESPONSES_WEB_SCHEMA)
    ]  # the client's, by chance of that name
    offer_own_web_tool({}, tools)
    assert read(written("web_open_url"), tools)[0] == []


@pytest.mark.parametrize("forced", [None, "web_search", "client_tool"])
@pytest.mark.parametrize("incremental", [False, True])
def test_remapped_streams_still_obey_named_tool_choice(forced, incremental):
    tools = [tool("web_search", RESPONSES_WEB_SCHEMA), tool("client_tool", {})]
    offer_own_web_tool(RESPONSES, tools)
    reader = ToolCallStreamer(
        (QWEN, *fallback_formats()),
        tools=tools,
        forced_tool_name=forced,
        incremental=incremental,
        recover_text=True,
    )
    out = []
    for char in written("open_url"):
        out.extend(reader.process_token(char))
    out.extend(reader.flush())
    expected = [] if forced == "client_tool" else ["web_search"]
    assert [c["name"] for c in reader.calls] == expected
    if reader.calls:
        assert json.loads(reader.calls[0]["arguments"]) == {
            "action": "open_page",
            "url": URL,
        }
        assert not "".join(o.text or "" for o in out).strip()


async def test_own_web_tools_are_isolated_in_overlapping_request_tasks():
    import asyncio

    start = asyncio.Event()
    tools = [tool("web_search", RESPONSES_WEB_SCHEMA)]

    async def request(defs):
        offer_own_web_tool(defs, tools)
        await start.wait()

        # The streaming keepalive reads the round in a child task; its context is inherited.
        async def round_():
            await asyncio.sleep(0)
            return read(written("open_url"), tools)[0]

        return await asyncio.create_task(round_())

    server = asyncio.create_task(request(RESPONSES))
    client = asyncio.create_task(request({}))
    await asyncio.sleep(0)
    start.set()
    got_server, got_client = await asyncio.gather(server, client)
    assert [c.name for c in got_server] == ["web_search"]
    assert got_client == []
    assert own_web_tool.get() is None
