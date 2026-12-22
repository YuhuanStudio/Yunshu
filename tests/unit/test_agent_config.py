"""What `yunshu launch` hands to Claude Code, Codex and opencode, derived from /v1/models."""

from __future__ import annotations

import tomllib

from yunshu_cli.integrations.agent_config import (
    ModelInfo,
    claude_code_env,
    codex_catalog,
    codex_provider_toml,
    opencode_provider,
)

ITEM = {
    "id": "qwen3.8-27b",
    "display_name": "Qwen3.8 27B",
    "max_input_tokens": 262144,
    "max_tokens": 131072,
    "context_length": 262144,
    "architecture": {
        "input_modalities": ["text", "image"],
        "output_modalities": ["text"],
    },
    "yunshu": {
        "context": {"length": 262144},
        "reasoning": {
            "supported": True,
            "effort_levels": ["xhigh", "medium", "low"],
            "default_effort": "xhigh",
        },
        "server_tools": {"web_search": {"available": True, "provider": "searxng"}},
    },
}


def test_model_info_from_models_item():
    m = ModelInfo.from_models_item(ITEM)
    assert m.id == "qwen3.8-27b" and m.context == 262144 and m.max_output == 131072
    assert m.vision and m.reasoning and m.effort_levels == ["xhigh", "medium", "low"]
    assert m.web_search and m.web_search_provider == "searxng"
    bare = ModelInfo.from_models_item({"id": "x"})
    assert bare.context == 131072 and not bare.reasoning and not bare.web_search


def test_claude_code_env():
    env = claude_code_env(
        ModelInfo.from_models_item(ITEM),
        "http://127.0.0.1:8000/",
        "tok",
        effort="medium",
    )
    assert (
        env["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:8000"
    )  # no trailing slash, no /v1
    assert env["ANTHROPIC_AUTH_TOKEN"] == "tok" and "ANTHROPIC_API_KEY" not in env
    for k in (
        "ANTHROPIC_MODEL",
        "ANTHROPIC_DEFAULT_OPUS_MODEL",
        "ANTHROPIC_DEFAULT_SONNET_MODEL",
        "ANTHROPIC_DEFAULT_HAIKU_MODEL",
        "ANTHROPIC_SMALL_FAST_MODEL",
        "CLAUDE_CODE_SUBAGENT_MODEL",
    ):
        assert env[k] == "qwen3.8-27b"
    assert env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == "262144"
    assert (
        "CLAUDE_CODE_AUTO_COMPACT_WINDOW" not in env
    )  # /context shows the real window
    assert env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "32000"
    assert env["CLAUDE_CODE_EFFORT_LEVEL"] == "medium"
    assert env["CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY"] == "1"


def test_codex_catalog_entry():
    cat = codex_catalog(ModelInfo.from_models_item(ITEM))
    (e,) = cat["models"]
    assert e["slug"] == "qwen3.8-27b" and e["context_window"] == 262144
    assert [x["effort"] for x in e["supported_reasoning_levels"]] == [
        "xhigh",
        "medium",
        "low",
    ]
    assert e["default_reasoning_level"] == "xhigh"
    assert e["input_modalities"] == ["text", "image"] and e["base_instructions"]
    assert e["visibility"] == "list" and e["shell_type"] == "shell_command"
    assert e["apply_patch_tool_type"] == "freeform"
    # a non-reasoning model offers no effort levels, so Codex sends none
    plain = codex_catalog(ModelInfo(id="m"))["models"][0]
    assert (
        plain["supported_reasoning_levels"] == []
        and "default_reasoning_level" not in plain
    )


def test_codex_toml_parses_and_carries_window():
    info = ModelInfo.from_models_item(ITEM)
    t = tomllib.loads(codex_provider_toml(info, "http://127.0.0.1:8000", "/x/cat.json"))
    assert t["model"] == "qwen3.8-27b" and t["model_provider"] == "yunshu"
    assert (
        t["model_context_window"] == 262144 and t["model_catalog_json"] == "/x/cat.json"
    )
    assert t["model_auto_compact_token_limit"] < 262144
    assert t["web_search"] == "live"
    p = t["model_providers"]["yunshu"]
    assert p["base_url"] == "http://127.0.0.1:8000/v1" and p["wire_api"] == "responses"
    off = tomllib.loads(codex_provider_toml(ModelInfo(id="m"), "http://h:1", "/c.json"))
    assert off["web_search"] == "disabled"


def test_opencode_provider_limits():
    p = opencode_provider(
        ModelInfo.from_models_item(ITEM), "http://127.0.0.1:8000", "k"
    )
    m = p["models"]["qwen3.8-27b"]
    assert m["limit"] == {"context": 262144, "output": 131072}
    assert m["reasoning"] and m["modalities"]["input"] == ["text", "image"]
    assert p["options"] == {"baseURL": "http://127.0.0.1:8000/v1", "apiKey": "k"}


def test_launch_dry_run_prints_the_config(monkeypatch):
    """`yunshu launch <tool> --dry-run` (options after the tool name) reads /v1/models and prints."""
    import httpx
    from typer.testing import CliRunner

    from yunshu_cli.integrations import launch_app

    def fake_get(method, url, **kw):
        if url.endswith("/health"):
            return httpx.Response(
                200, json={"status": "ok"}, request=httpx.Request(method, url)
            )
        return httpx.Response(
            200, json={"data": [ITEM]}, request=httpx.Request(method, url)
        )

    monkeypatch.setattr(httpx, "get", lambda url, **kw: fake_get("GET", url, **kw))
    runner = CliRunner()
    for tool, needle in (
        ("claude", "CLAUDE_CODE_MAX_CONTEXT_TOKENS=262144"),
        ("codex", "model_context_window=262144"),
        ("opencode", '"context": 262144'),
    ):
        r = runner.invoke(
            launch_app, [tool, "--dry-run", "-u", "http://127.0.0.1:8000"]
        )
        assert r.exit_code == 0, (tool, r.output)
        assert needle in r.output, (tool, r.output)
    r = runner.invoke(
        launch_app, ["claude", "--dry-run", "--effort", "medium", "-u", "http://h:1"]
    )
    assert "CLAUDE_CODE_EFFORT_LEVEL=medium" in r.output


def test_claude_env_keeps_proactive_compaction():
    """With CLAUDE_CODE_DISABLE_UNKNOWN_MODEL_WINDOW_ENFORCEMENT Claude Code compacts only after the server
    refuses the conversation; the served window alone is enough for an id it does not know."""
    env = claude_code_env(ModelInfo(id="Qwen4-35B", context=1_000_000), "http://x", "")
    assert not {
        "CLAUDE_CODE_DISABLE_UNKNOWN_MODEL_WINDOW_ENFORCEMENT",
        "DISABLE_COMPACT",
        "DISABLE_AUTO_COMPACT",
    } & set(env)
    assert env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == "1000000"
