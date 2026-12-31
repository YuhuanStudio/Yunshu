"""Hardening: what a stdio MCP server's process inherits."""

from yunshu_engine.mcp_client import parse_server, server_env


def test_the_child_gets_what_it_needs_and_what_its_entry_names(monkeypatch):
    monkeypatch.setenv("PATH", "/usr/bin")
    monkeypatch.setenv("LC_CTYPE", "UTF-8")
    monkeypatch.setenv("YUNSHU_AUTH_TOKEN", "secret")
    monkeypatch.setenv("TAVILY_API_KEY", "secret")
    monkeypatch.setenv("GITHUB_TOKEN", "named")
    plain = server_env(parse_server("a", {"command": "x"}))
    assert plain["PATH"] == "/usr/bin" and plain["LC_CTYPE"] == "UTF-8"
    assert "secret" not in plain.values() and "GITHUB_TOKEN" not in plain
    named = parse_server(
        "b",
        {
            "command": "x",
            "env_vars": ["GITHUB_TOKEN", "ABSENT"],
            "env": {"EXTRA": "1"},
        },
    )
    env = server_env(named)
    assert not named.problem
    assert env["GITHUB_TOKEN"] == "named" and env["EXTRA"] == "1"
    assert "ABSENT" not in env and "YUNSHU_AUTH_TOKEN" not in env
