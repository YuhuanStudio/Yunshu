"""Two hosted MCP servers never share a function name, in the Responses and the Anthropic loop: label ``a`` with tool
``b__c`` and label ``a__b`` with tool ``c`` both spell ``a__b__c``."""

import asyncio

import pytest

from yunshu_engine.mcp_connection import McpTool
from yunshu_gateway.server_tools import anthropic_loop, responses_loop, runtime
from yunshu_gateway.wire.parsers.anthropic import AnthropicMessagesRequest
from yunshu_gateway.wire.parsers.responses import ResponsesRequest

SERVERS = {"a": "b__c", "a__b": "c"}


class Conn:
    def __init__(self, tool):
        self.tool = tool

    async def list_tools(self):
        return [McpTool(self.tool)]

    async def close(self):
        pass


@pytest.fixture(autouse=True)
def hosted(monkeypatch):
    async def connect(self, key, url, **kw):
        return self._mcp.setdefault(key, Conn(SERVERS[key]))

    monkeypatch.setattr(runtime.ServerToolRuntime, "mcp_connect", connect)


def check(setup):
    mcp = {f: d for f, d in setup.rt.defs.items() if d.kind == "mcp"}
    assert {(d.server_name, d.tool_name) for d in mcp.values()} == set(SERVERS.items())
    assert len(mcp) == 2 and all(f == d.fname for f, d in mcp.items())
    assert [d.fname for d in setup.defs] == list(mcp)


def test_responses():
    req = ResponsesRequest(
        model="m",
        input="hi",
        tools=[
            {"type": "mcp", "server_label": label, "server_url": "http://x"}
            for label in SERVERS
        ],
    )
    check(asyncio.run(responses_loop._setup(req)))


def test_anthropic():
    req = AnthropicMessagesRequest(
        model="m",
        max_tokens=8,
        messages=[{"role": "user", "content": "hi"}],
        mcp_servers=[
            {"type": "url", "url": "http://x", "name": name}
            for name in [*SERVERS, "a"]  # a server named twice adds nothing
        ],
    )
    check(asyncio.run(anthropic_loop._setup(req)))
