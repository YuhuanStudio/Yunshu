"""Tests for MCP Client Manager."""

import json

import pytest


class TestMCPServerConfig:
    def test_config_defaults(self):
        from yunshu_engine.mcp_client import MCPServerConfig

        config = MCPServerConfig(server_id="test")
        assert config.transport == "stdio"
        assert config.enabled is True
        assert config.command == ""


class TestMCPClientManager:
    def test_empty_manager(self):
        from yunshu_engine.mcp_client import MCPClientManager

        mgr = MCPClientManager()
        stats = mgr.get_stats()
        assert stats["connected_servers"] == 0
        assert stats["total_tools"] == 0

    def test_list_tools_empty(self):
        from yunshu_engine.mcp_client import MCPClientManager

        mgr = MCPClientManager()
        assert mgr.list_tools() == []

    def test_get_tools_as_openai_empty(self):
        from yunshu_engine.mcp_client import MCPClientManager

        mgr = MCPClientManager()
        assert mgr.get_tools_as_openai() == []

    def test_call_tool_not_found(self):
        from yunshu_engine.mcp_client import MCPClientManager

        mgr = MCPClientManager()
        with pytest.raises(KeyError):
            import asyncio

            asyncio.run(mgr.call_tool("nonexistent", {}))

    def test_parse_config_file(self, tmp_path):
        from yunshu_engine.mcp_client import MCPClientManager

        config = {
            "mcpServers": {
                "filesystem": {
                    "command": "npx",
                    "args": ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"],
                    "transport": "stdio",
                },
                "search": {
                    "url": "http://localhost:3001",
                    "transport": "sse",
                },
            }
        }
        config_path = tmp_path / "mcp.json"
        config_path.write_text(json.dumps(config))

        mgr = MCPClientManager()
        configs = mgr._parse_config_file(config_path)
        assert len(configs) == 2
        assert configs[0].server_id == "filesystem"
        assert configs[0].transport == "stdio"
        assert configs[1].server_id == "search"
        assert configs[1].transport == "sse"

    def test_parse_nonexistent_config(self, tmp_path):
        from yunshu_engine.mcp_client import MCPClientManager

        mgr = MCPClientManager()
        configs = mgr._parse_config_file(tmp_path / "nonexistent.json")
        assert configs == []

    def test_load_config_env(self, monkeypatch):
        from yunshu_engine.mcp_client import MCPClientManager

        servers = json.dumps(
            [{"id": "test", "command": "echo", "transport": "stdio", "enabled": False}]
        )
        monkeypatch.setenv("YUNSHU_MCP_SERVERS", servers)
        mgr = MCPClientManager()
        # This is async, just test the config parsing
        import asyncio

        result = asyncio.run(mgr.load_config())
        assert result == 0  # disabled, so 0 connected


class TestMCPServerConnection:
    def test_connection_initial_state(self):
        from yunshu_engine.mcp_client import MCPServerConfig, MCPServerConnection

        config = MCPServerConfig(server_id="test", command="echo")
        conn = MCPServerConnection(config)
        assert conn.is_connected is False
        assert conn.tools == []


@pytest.mark.asyncio
async def test_a_failed_tool_call_is_an_error_not_an_empty_result():
    from yunshu_engine.mcp_client import (
        MCPCallError,
        MCPServerConfig,
        MCPServerConnection,
    )

    conn = MCPServerConnection(MCPServerConfig("dead", transport="stdio"))  # no process
    with pytest.raises(MCPCallError, match="dead"):
        await conn.call_tool("t", {})
    assert (
        await conn._send_request("tools/list", {}) is None
    )  # discovery stays best-effort


@pytest.mark.asyncio
async def test_http_servers_use_the_one_connection_class(monkeypatch):
    """The engine's HTTP transport is mcp_connection.McpConnection (private addresses allowed for configured servers)."""
    from types import SimpleNamespace

    from yunshu_engine import mcp_connection
    from yunshu_engine.mcp_client import (
        MCPCallError,
        MCPServerConfig,
        MCPServerConnection,
    )

    made = {}

    class Fake:
        def __init__(self, url, *, headers=None, allow_private=None, **kw):
            made.update(url=url, headers=headers, allow_private=allow_private)
            self.closed = False

        async def connect(self):
            pass

        async def list_tools(self):
            return [mcp_connection.McpTool("echo", "says it", {"type": "object"})]

        async def call_tool(self, name, arguments):
            if name == "boom":
                raise mcp_connection.McpError("tool failed")
            return SimpleNamespace(
                raw={"content": [{"type": "text", "text": arguments["x"]}]}
            )

        async def close(self):
            self.closed = True

    monkeypatch.setattr(mcp_connection, "McpConnection", Fake)
    conn = MCPServerConnection(
        MCPServerConfig(
            "h",
            transport="streamable_http",
            url="http://127.0.0.1:9/mcp",
            headers={"X": "1"},
        )
    )
    assert await conn.connect()
    assert made == {
        "url": "http://127.0.0.1:9/mcp",
        "headers": {"X": "1"},
        "allow_private": True,
    }
    assert [t.name for t in conn.tools] == ["echo"]
    assert (await conn.call_tool("echo", {"x": "hi"}))["content"][0]["text"] == "hi"
    with pytest.raises(MCPCallError, match="tool failed"):
        await conn.call_tool("boom", {})
    http = conn._http
    await conn.disconnect()
    assert http.closed and conn._http is None


class TestMCPConfigFormat:
    """YUNSHU_MCP_CONFIG is JSON only; the setting text must say so and a YAML file must be refused, not half-read."""

    def test_setting_text_names_json_only(self):
        from yunshu_engine import settings

        assert "YAML" not in settings.REGISTRY["YUNSHU_MCP_CONFIG"].description

    def test_yaml_file_is_refused(self, tmp_path, caplog):
        from yunshu_engine.mcp_client import MCPClientManager

        path = tmp_path / "mcp.yaml"
        path.write_text("mcpServers:\n  a:\n    command: x\n")
        with caplog.at_level("ERROR"):
            assert MCPClientManager()._parse_config_file(path) == []
        assert "must be JSON" in caplog.text

    def test_json_file_with_servers_key(self, tmp_path):
        from yunshu_engine.mcp_client import MCPClientManager

        path = tmp_path / "mcp.json"
        path.write_text(json.dumps({"servers": [{"id": "a", "command": "x"}]}))
        configs = MCPClientManager()._parse_config_file(path)
        assert [c.server_id for c in configs] == ["a"]
