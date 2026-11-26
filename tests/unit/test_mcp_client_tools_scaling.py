"""MCPClientManager.get_tools_as_openai reads each tool once (it used to scan the server's tool list for every tool)."""

import pytest

from yunshu_engine.mcp_client import MCPClientManager


class _Tool:
    reads = 0

    def __init__(self, name):
        self._name = name
        self.description = "d"
        self.input_schema = {}

    @property
    def name(self):
        _Tool.reads += 1
        return self._name


class _Conn:
    def __init__(self, n):
        self.tools = [_Tool(f"t{i}") for i in range(n)]


@pytest.mark.parametrize("n", [100, 400, 1600])
def test_listing_is_linear_in_tools(n):
    mgr = MCPClientManager()
    conn = _Conn(n)
    mgr._servers["s"] = conn
    mgr._tool_index = {t._name: conn for t in conn.tools}
    _Tool.reads = 0
    out = mgr.get_tools_as_openai()
    assert [o["function"]["name"] for o in out] == [f"t{i}" for i in range(n)]
    assert _Tool.reads <= 4 * n  # old: about n * n / 2 name reads
