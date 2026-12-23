"""`yunshu launch` must not destroy or silently change what belongs to the user's other tools
(CLI-01 to CLI-05)."""

from __future__ import annotations

import json
import os
import stat
import tomllib
from pathlib import Path

import pytest

from yunshu_cli import integrations
from yunshu_cli.integrations import (
    CodexIntegration,
    OpenCodeIntegration,
    PiIntegration,
)
from yunshu_cli.integrations.agent_config import ModelInfo
from yunshu_cli.integrations.config_edit import (
    ConfigError,
    backup_path,
    parse_jsonc,
    set_json_entry,
    set_jsonc_member,
)

INFO = ModelInfo(id="org/qwen", context=262144, reasoning=True)


class Launched(Exception):  # noqa: N818  (it stands in for exec)
    pass


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A scratch HOME holding a config of every tool, and a launcher that stops at exec."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("OPENCODE_CONFIG_CONTENT", raising=False)
    monkeypatch.setattr(
        PiIntegration, "MODELS_PATH", tmp_path / ".pi/agent/models.json"
    )

    def execvpe(file, args, env):
        raise Launched(args, env)

    monkeypatch.setattr(integrations.os, "execvpe", execvpe)
    files = {
        ".codex/config.toml": (
            'model = "gpt-5"\nmodel_provider = "openai"\n\n'
            '[model_providers."yunshu"]\nname = "mine"\n\n'
            "[mcp_servers.keep]  # my server\ncommand = 'x'\n"
        ),
        ".config/opencode/opencode.json": (
            '{\n  // mine\n  "model": "anthropic/x",\n  "mcp": {},\n}\n'
        ),
        ".pi/agent/settings.json": '{"defaultProvider": "anthropic"}\n',
    }
    for name, text in files.items():
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    return tmp_path, files


def _launch(integration, key=""):
    with pytest.raises(Launched) as e:
        integration.launch("http://127.0.0.1:8000", key, INFO.id, info=INFO)
    return e.value.args


def _unchanged(root, files):
    for name, text in files.items():
        assert (root / name).read_text() == text, name


def test_codex_is_configured_for_this_launch_only(home):
    root, files = home
    args, env = _launch(CodexIntegration())
    _unchanged(root, files)
    assert sorted(p.name for p in (root / ".codex").iterdir()) == ["config.toml"]
    assert args[-2:] == ["-m", "org/qwen"] and env["YUNSHU_API_KEY"] == "yunshu"
    pairs = [args[i + 1] for i, a in enumerate(args) if a == "-c"]
    cfg = tomllib.loads("\n".join(pairs))  # every override is a TOML assignment
    assert cfg["model_provider"] == "yunshu" and cfg["model_context_window"] == 262144
    assert cfg["model_providers"]["yunshu"]["base_url"] == "http://127.0.0.1:8000/v1"
    catalog = Path(cfg["model_catalog_json"])
    assert catalog.parent == root / ".yunshu" / "launch"
    assert json.loads(catalog.read_text())["models"][0]["slug"] == "org/qwen"


def test_opencode_is_configured_for_this_launch_only(home):
    root, files = home
    args, env = _launch(OpenCodeIntegration(), key="k")
    _unchanged(root, files)
    assert args == ["opencode", "--model", "yunshu/org/qwen"]
    cfg = json.loads(env["OPENCODE_CONFIG_CONTENT"])
    assert cfg["model"] == "yunshu/org/qwen"
    assert cfg["provider"]["yunshu"]["options"]["apiKey"] == "k"


def test_opencode_keeps_inline_config_already_in_the_shell(home, monkeypatch):
    monkeypatch.setenv(
        "OPENCODE_CONFIG_CONTENT", '{"theme": "t", "provider": {"o": {}}} // x'
    )
    _, env = _launch(OpenCodeIntegration())
    cfg = json.loads(env["OPENCODE_CONFIG_CONTENT"])
    assert cfg["theme"] == "t" and set(cfg["provider"]) == {"o", "yunshu"}
    monkeypatch.setenv("OPENCODE_CONFIG_CONTENT", "not json")
    with pytest.raises(ConfigError):
        OpenCodeIntegration().launch("http://127.0.0.1:8000", "", INFO.id, info=INFO)


def test_pi_adds_its_provider_and_leaves_the_rest(home):
    root, files = home
    models = root / ".pi/agent/models.json"
    old = (
        '// my providers\n{\n  "providers": {\n'
        '    "ollama": {"baseUrl": "http://o"}, // local\n  },\n  "extra": [1, 2,],\n}\n'
    )
    models.write_text(old)
    models.chmod(0o644)
    args, _ = _launch(PiIntegration(), key="secret")
    new = models.read_text()
    assert args == ["pi", "--model", "yunshu/org/qwen"]
    _unchanged(root, files)  # settings.json: Pi's default provider is the user's
    for line in old.splitlines():
        assert line in new.splitlines(), line
    data = parse_jsonc(new).value
    assert data["providers"]["yunshu"]["apiKey"] == "secret"
    assert data["providers"]["ollama"] == {"baseUrl": "http://o"}
    (entry,) = data["providers"]["yunshu"]["models"]
    assert entry["contextWindow"] == 262144 and entry["maxTokens"] == INFO.max_output
    assert entry["reasoning"] is True
    assert stat.S_IMODE(models.stat().st_mode) == 0o600
    assert backup_path(models).read_text() == old

    # a second run changes nothing
    before = (models.stat().st_mtime_ns, backup_path(models).stat().st_mtime_ns)
    _launch(PiIntegration(), key="secret")
    assert (models.stat().st_mtime_ns, backup_path(models).stat().st_mtime_ns) == before
    assert sorted(p.name for p in models.parent.iterdir()) == [
        "models.json",
        "models.json.yunshu-bak",
        "settings.json",
    ]


@pytest.mark.parametrize(
    "text",
    [
        '{"providers": {',
        '{"providers": []}',
        "[1]",
        '{"a": 1} x',
        "\xff",
    ],
)
def test_a_file_that_cannot_be_edited_is_left_alone(tmp_path, text):
    path = tmp_path / "models.json"
    path.write_bytes(text.encode("latin-1"))
    with pytest.raises(ConfigError, match="models.json"):
        set_json_entry(path, ("providers", "yunshu"), {"a": 1})
    assert path.read_bytes() == text.encode("latin-1")
    assert list(tmp_path.iterdir()) == [path]


def test_a_failed_backup_or_write_leaves_the_file_as_it_was(tmp_path, monkeypatch):
    path = tmp_path / "models.json"
    path.write_text("{}")

    def refuse(*a):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", refuse)
    with pytest.raises(ConfigError, match="disk full"):
        set_json_entry(path, ("providers", "yunshu"), {})
    assert path.read_text() == "{}" and list(tmp_path.iterdir()) == [path]


def test_a_symlinked_config_stays_a_symlink(tmp_path):
    real = tmp_path / "dotfiles.json"
    real.write_text("{}")
    link = tmp_path / "models.json"
    link.symlink_to(real)
    set_json_entry(link, ("providers", "yunshu"), {"a": 1})
    assert link.is_symlink()
    assert json.loads(real.read_text()) == {"providers": {"yunshu": {"a": 1}}}


@pytest.mark.parametrize(
    "text",
    [
        "",
        "{}",
        "{ }\n",
        "{\n  // only a comment\n}\n",
        '{"providers":{}}',
        '{"providers":{"a":1}}',
        '{\n  "providers": {\n    "yunshu": {"old": 1}, /* c */\n    "b": 2\n  }\n}\n',
        '{\n\t"x": "// not a comment, {",\n}',
        '{"x": 1 /* tail */}',
        '{"x": 1 // tail\n}',
        '{"x": 1, // tail\n}',
    ],
)
def test_set_member_shapes(text):
    value = {"k": "v", "n": [1]}
    out = set_jsonc_member(text, ("providers", "yunshu"), value)
    got = parse_jsonc(out).value
    assert got["providers"]["yunshu"] == value
    if text.strip():
        was = parse_jsonc(text).value
        was.setdefault("providers", {})["yunshu"] = value
        assert got == was
    for comment in ("// only a comment", "/* c */", "/* tail */", "// tail"):
        assert (comment in out) == (comment in text)
    assert set_jsonc_member(out, ("providers", "yunshu"), value) == out


def test_launch_says_so_when_it_cannot_edit(home, monkeypatch):
    import httpx
    from typer.testing import CliRunner

    root, _ = home
    models = root / ".pi/agent/models.json"
    models.write_text("{broken")
    monkeypatch.setattr(
        httpx,
        "get",
        lambda url, **kw: httpx.Response(
            200, json={"data": [{"id": "m"}]}, request=httpx.Request("GET", url)
        ),
    )
    monkeypatch.setattr(PiIntegration, "is_installed", lambda self: True)
    r = CliRunner().invoke(
        integrations.launch_app, ["pi", "-m", "m", "-u", "http://127.0.0.1:18999"]
    )
    assert r.exit_code == 1, r.output
    assert "Nothing was changed" in " ".join(r.output.split())
    assert models.read_text() == "{broken"


@pytest.mark.parametrize("tool", ["claude", "codex", "opencode", "pi"])
def test_dry_run_never_prints_the_key(home, monkeypatch, tool):
    import httpx
    from typer.testing import CliRunner

    monkeypatch.setattr(
        httpx,
        "get",
        lambda url, **kw: httpx.Response(
            200, json={"data": [{"id": "m"}]}, request=httpx.Request("GET", url)
        ),
    )
    r = CliRunner().invoke(
        integrations.launch_app,
        [tool, "--dry-run", "-m", "m", "-k", "sk-REAL-SECRET", "-u", "http://h:1"],
    )
    assert r.exit_code == 0, r.output
    assert "sk-REAL-SECRET" not in r.output


@pytest.mark.parametrize("variable", ["YUNSHU_API_KEY", "YUNSHU_AUTH_TOKEN"])  # B-031
@pytest.mark.parametrize("tool", ["claude", "codex", "opencode", "pi"])
def test_launch_uses_the_key_and_the_address_it_was_given(
    home, monkeypatch, tool, variable
):
    import httpx
    from typer.testing import CliRunner

    monkeypatch.setenv(variable, "sk-from-env")
    seen = []

    def get(url, **kw):
        seen.append((url, (kw.get("headers") or {}).get("Authorization")))
        return httpx.Response(
            200, json={"data": [{"id": "m"}]}, request=httpx.Request("GET", url)
        )

    monkeypatch.setattr(httpx, "get", get)
    cls = type(integrations.INTEGRATIONS[tool])
    monkeypatch.setattr(cls, "is_installed", lambda self: True)
    monkeypatch.setattr(integrations, "_statusline_command", lambda url: f"s {url}")
    url = "https://[::1]:9443/yunshu/v1/"  # a proxy path, TLS, IPv6 (B-093)
    with pytest.raises(Launched) as e:
        CliRunner().invoke(
            integrations.launch_app, [tool, "-u", url], catch_exceptions=False
        )
    args, env = e.value.args
    assert ("https://[::1]:9443/yunshu/v1/models", "Bearer sk-from-env") in seen
    models = home[0] / ".pi/agent/models.json"
    given = (
        " ".join(args) + json.dumps(env) + (models.read_text() if tool == "pi" else "")
    )
    base = "https://[::1]:9443/yunshu"
    assert (
        base in given and "http://[::1]" not in given and base + "/v1/v1" not in given
    )
    assert "sk-from-env" in given


def test_a_project_status_line_is_not_replaced(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".claude").mkdir()
    (tmp_path / ".claude/settings.local.json").write_text('{"statusLine": {"x": 1}}')
    assert integrations._claude_user_settings({})["statusLine"] == {"x": 1}


def test_a_refused_key_is_not_reported_as_no_model(home, monkeypatch):
    import httpx
    from typer.testing import CliRunner

    def get(url, **kw):
        code = 200 if url.endswith("/health") else 401
        return httpx.Response(
            code, json={"detail": "bad key"}, request=httpx.Request("GET", url)
        )

    monkeypatch.setattr(httpx, "get", get)
    r = CliRunner().invoke(
        integrations.launch_app, ["claude", "--dry-run", "-u", "http://127.0.0.1:18999"]
    )
    assert r.exit_code == 1 and "No model" not in r.output
    assert "--api-key" in " ".join(r.output.split()), r.output


def test_launch_marks_health_and_model_card_reads_internal(home, monkeypatch):
    import httpx
    from typer.testing import CliRunner

    seen = {}

    def get(url, **kwargs):
        seen[url.rsplit("/", 1)[-1]] = kwargs.get("headers", {})
        return httpx.Response(
            200, json={"data": [{"id": "m"}]}, request=httpx.Request("GET", url)
        )

    monkeypatch.setattr(httpx, "get", get)
    result = CliRunner().invoke(
        integrations.launch_app,
        ["claude", "--dry-run", "-m", "m", "-u", "http://127.0.0.1:18999"],
    )
    assert result.exit_code == 0, result.output
    assert seen["health"]["X-Yunshu-Internal"] == "1"
    assert seen["models"]["X-Yunshu-Internal"] == "1"


def test_launch_marks_automatic_model_discovery_internal(home, monkeypatch):
    import httpx
    from typer.testing import CliRunner

    seen = []

    def get(url, **kwargs):
        seen.append((url.rsplit("/", 1)[-1], kwargs.get("headers", {})))
        return httpx.Response(
            200, json={"data": [{"id": "m"}]}, request=httpx.Request("GET", url)
        )

    monkeypatch.setattr(httpx, "get", get)
    result = CliRunner().invoke(
        integrations.launch_app,
        ["claude", "--dry-run", "-u", "http://127.0.0.1:18999"],
    )
    assert result.exit_code == 0, result.output
    assert [name for name, _ in seen].count("models") == 2
    assert any(name == "status" for name, _ in seen)
    assert all(headers.get("X-Yunshu-Internal") == "1" for _, headers in seen)
