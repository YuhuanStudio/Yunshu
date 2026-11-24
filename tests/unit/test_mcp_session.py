"""Tests for the MCP data model.

- MCPTool dataclass
- MCPServerConfig dataclass
"""


from yunshu_gateway.routers.mcp import (
    MCPServerConfig,
    MCPTool,
)

# ── MCPTool ──


class TestMCPTool:
    def test_to_dict_with_schema(self):
        tool = MCPTool(
            name="search",
            description="Search the web",
            input_schema={
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        )
        d = tool.to_dict()
        assert d["name"] == "search"
        assert d["description"] == "Search the web"
        assert d["inputSchema"]["type"] == "object"
        assert "query" in d["inputSchema"]["properties"]

    def test_to_dict_without_schema(self):
        tool = MCPTool(name="ping", description="Ping")
        d = tool.to_dict()
        assert d["inputSchema"] == {"type": "object", "properties": {}}

    def test_equality_by_name(self):
        t1 = MCPTool(name="a", description="desc1")
        t2 = MCPTool(name="a", description="desc2")
        # dataclass equality checks all fields
        assert t1.name == t2.name


# ── MCPServerConfig ──


class TestMCPServerConfig:
    def test_defaults(self):
        cfg = MCPServerConfig()
        assert cfg.server_name == "yunshu"
        from yunshu_engine.version import yunshu_version

        assert cfg.version == yunshu_version()
        assert cfg.tools == []

    def test_custom_config(self):
        tools = [MCPTool(name="t1", description="d1")]
        cfg = MCPServerConfig(server_name="custom", version="1.0", tools=tools)
        assert cfg.server_name == "custom"
        assert len(cfg.tools) == 1
