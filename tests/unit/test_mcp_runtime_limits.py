"""MCP results and scheduling stay bounded without replaying uncertain writes."""

import asyncio
import time

import pytest

from yunshu_engine.mcp_client import (
    MCPServerConfig,
    MCPServerConnection,
    MCPServerHandle,
    parse_server,
)
from yunshu_engine.mcp_connection import McpCallResult, McpError
from yunshu_gateway.server_tools import runtime
from yunshu_gateway.server_tools.runtime import ServerToolDef, ServerToolRuntime


def tool(name="poll", server="s"):
    return ServerToolDef(
        f"{server}__{name}", "mcp", "", {}, server_name=server, tool_name=name
    )


def scripted(answers, config=None):
    """A connection that gives these answers, and when it was asked."""
    left, asked = list(answers), []

    class Conn:
        async def call_tool(self, name, args):
            asked.append(time.monotonic())
            return McpCallResult(
                left.pop(0) if len(left) > 1 else left[0], [], False, {}
            )

    conn = Conn()
    if config:
        conn.config = config
    return conn, asked


@pytest.fixture
def quick(monkeypatch):
    monkeypatch.setattr(runtime, "_POLL_FIRST_S", 0.02)
    monkeypatch.setattr(runtime, "_POLL_MOST_S", 0.05)


async def test_asking_again_waits_until_the_state_changes(quick):
    queued, running = '{"status":"QUEUING","at":%d}', '{"status": "RUNNING"}'
    answers = [queued % 1, queued % 2, queued % 3, running, running, '{"status":"COMPLETED"}']  # fmt: skip
    conn, asked = scripted(answers)
    poll = tool()
    poll.mcp_read_only = True
    rt = ServerToolRuntime([poll])
    rt._mcp["s"] = conn
    said = [(await rt.execute("s__poll", {"id": "one"})).text for _ in range(3)]
    assert said == [queued % 1, running, '{"status":"COMPLETED"}']
    assert len(asked) == 6 and asked[1] - asked[0] >= 0.019
    # an end state is an ordinary answer: asked again at once
    before = time.monotonic()
    await rt.execute("s__poll", {"id": "one"})
    assert time.monotonic() - before < 0.015


async def test_it_ends_with_the_running_state_after_a_while(quick, monkeypatch):
    monkeypatch.setattr(runtime, "_POLL_HOLD_S", 0.1)
    conn, asked = scripted(['{"state":"running"}'])
    poll = tool()
    poll.mcp_read_only = True
    rt = ServerToolRuntime([poll])
    rt._mcp["s"] = conn
    await rt.execute("s__poll", {})
    out = await rt.execute("s__poll", {})
    assert not out.is_error and "running" in out.text and len(asked) > 2


async def test_only_a_declared_poll_is_asked_again(quick):
    conn, asked = scripted(['{"status":"queued"}'])
    rt = ServerToolRuntime([tool("create")])
    rt._mcp["s"] = conn
    for _ in range(2):
        await rt.execute("s__create", {"prompt": "p"})
    assert len(asked) == 2  # what the model asked for, nothing more


async def test_poll_interval_is_per_tool_and_arguments(quick):
    config = MCPServerConfig("s", min_interval_s={"poll": 0.1})
    conn, asked = scripted(["working on it"], config)
    rt = ServerToolRuntime([tool("create"), tool()])
    rt._mcp["s"] = conn
    await rt.execute("s__create", {})
    for id_ in ("one", "two", "one"):
        await rt.execute("s__poll", {"id": id_})
    assert len(asked) == 4
    assert asked[2] - asked[0] < 0.09 <= asked[3] - asked[1]


async def test_unknown_side_effect_is_reported_and_not_called_again():
    calls = []

    class Conn:
        async def call_tool(self, name, args):
            calls.append(args)
            raise McpError("connection lost", uncertain=True)

    rt = ServerToolRuntime([tool("create")])
    rt._mcp["s"] = Conn()
    for _ in range(2):
        out = await rt.execute("s__create", {"prompt": "p"})
        assert out.is_error
        assert (
            "unknown" in out.text
            and "may have been carried out and charged" in out.text
        )
    assert calls == [{"prompt": "p"}]


async def test_context_cap_keeps_original_content_and_iserror_text():
    original = "missing right: " + "a" * 135_000
    content = [
        {"type": "text", "text": original},
        {"type": "resource_link", "uri": "https://example.com/result"},
    ]

    class Conn:
        async def call_tool(self, name, args):
            return McpCallResult(
                original, content, True, {"content": content, "isError": True}
            )

    rt = ServerToolRuntime([tool()])
    rt._mcp["s"] = Conn()
    out = await rt.execute("s__poll", {})
    assert len(out.text) < 17_000 and "omitted" in out.text and "original" in out.text
    assert out.mcp_content == content
    assert out.mcp_output == original and out.error_message == original
    assert out.is_error


async def test_configured_calls_share_one_server_bound_across_handles(monkeypatch):
    config = parse_server(
        "s", {"url": "https://example.com/mcp", "max_concurrent_calls": 3}
    )
    assert not config.problem
    conn = MCPServerConnection(config)
    active = peak = 0
    entered = asyncio.Event()
    release = asyncio.Event()

    async def ensure():
        pass

    async def call(name, args):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        if active == 3:
            entered.set()
        await release.wait()
        active -= 1
        return {"content": [{"type": "text", "text": "ok"}]}

    monkeypatch.setattr(conn, "ensure", ensure)
    monkeypatch.setattr(conn, "call_tool", call)
    handles = [MCPServerHandle(conn) for _ in range(40)]
    tasks = [asyncio.create_task(h.call_tool("read", {})) for h in handles]
    try:
        await asyncio.wait_for(entered.wait(), 2)
        for _ in range(3):
            await asyncio.sleep(0)
        assert peak == 3
    finally:
        release.set()
        await asyncio.gather(*tasks)
    assert peak == 3


@pytest.mark.parametrize(
    "field,value",
    [
        ("max_concurrent_calls", 0),
        ("max_concurrent_calls", 1.5),
        ("max_concurrent_calls", True),
        ("max_result_chars", 0),
        ("max_result_chars", float("inf")),
    ],
)
def test_invalid_operator_limits_fail_closed(field, value):
    config = parse_server("s", {"url": "https://example.com/mcp", field: value})
    assert field in config.problem


async def test_url_server_bounds_forty_parallel_calls_and_keeps_200_error_text():
    from yunshu_engine.mcp_connection import call_result

    active = peak = 0
    calls = []
    entered, release = asyncio.Event(), asyncio.Event()

    class Conn:
        async def call_tool(self, name, args):
            nonlocal active, peak
            calls.append(args)
            active += 1
            peak = max(peak, active)
            if active == 4:
                entered.set()
            await release.wait()
            active -= 1
            return call_result(
                {
                    "isError": True,
                    "content": [
                        {
                            "type": "text",
                            "text": "too many requests, retry shortly; missing right",
                        }
                    ],
                }
            )

    rt = ServerToolRuntime([tool()])
    rt._mcp["s"] = Conn()
    tasks = [asyncio.create_task(rt.execute("s__poll", {"id": i})) for i in range(40)]
    try:
        await asyncio.wait_for(entered.wait(), 2)
        await asyncio.sleep(0)
        assert peak == 4
    finally:
        release.set()
        outcomes = await asyncio.gather(*tasks)
    assert len(calls) == 40 and peak == 4
    assert all(
        o.is_error and o.text == "too many requests, retry shortly; missing right"
        for o in outcomes
    )
    assert all(o.mcp_output == o.text for o in outcomes)


async def test_uncertain_action_cannot_be_replayed_from_the_same_turn_queue():
    entered, release = asyncio.Event(), asyncio.Event()

    class Conn:
        config = MCPServerConfig("s", max_concurrent_calls=1)
        count = 0

        async def call_tool(self, name, args):
            self.count += 1
            entered.set()
            await release.wait()
            raise McpError("lost", uncertain=True)

    conn = Conn()
    rt = ServerToolRuntime([tool("create")])
    rt._mcp["s"] = conn
    first = asyncio.create_task(rt.execute("s__create", {}))
    await entered.wait()
    second = asyncio.create_task(rt.execute("s__create", {}))
    await asyncio.sleep(0)
    release.set()
    outcomes = await asyncio.gather(first, second)
    assert conn.count == 1 and all("result unknown" in o.text for o in outcomes)


async def test_configured_context_limit_is_used_and_replay_is_bounded(monkeypatch):
    from yunshu_engine.mcp_connection import call_result
    from yunshu_gateway.server_tools import anthropic_loop, responses_loop

    original = "x" * 135_000

    class Conn:
        config = MCPServerConfig("s", max_result_chars=1234)

        async def call_tool(self, name, args):
            return call_result({"content": [{"type": "text", "text": original}]})

    rt = ServerToolRuntime([tool()])
    rt._mcp["s"] = Conn()
    out = await rt.execute("s__poll", {})
    assert out.text.startswith("x" * 1234 + "\n[")
    assert out.mcp_output == original
    item = {
        "type": "mcp_call",
        "id": "c",
        "server_label": "s",
        "name": "poll",
        "output": original,
    }
    assert len(responses_loop.input_item_to_messages(item)[1]["content"]) < 17_000
    block = {
        "type": "mcp_tool_result",
        "tool_use_id": "c",
        "content": [{"type": "text", "text": original}],
    }
    history = anthropic_loop.normalize_history(
        [{"role": "assistant", "content": [block]}], owner="fresh"
    )
    assert len(history[-1]["content"][0]["content"]) < 17_000


@pytest.mark.parametrize("read_only,expected_calls", [(False, 1), (True, 2)])
async def test_an_iserror_result_does_not_resend_a_non_readonly_action(
    read_only, expected_calls
):
    from yunshu_engine.mcp_connection import McpTool, call_result

    definition = runtime.mcp_tool_to_def(
        "s", McpTool("create", "", {}, {"readOnlyHint": read_only}), "s__create"
    )
    calls = []

    class Conn:
        async def call_tool(self, name, args):
            calls.append(args)
            return call_result(
                {
                    "isError": True,
                    "content": [
                        {"type": "text", "text": "too many requests, retry shortly"}
                    ],
                }
            )

    rt = ServerToolRuntime([definition])
    rt._mcp["s"] = Conn()
    first = await rt.execute("s__create", {})
    second = await rt.execute("s__create", {})
    assert first.mcp_output == second.mcp_output == "too many requests, retry shortly"
    assert len(calls) == expected_calls
