"""`service install` must not report success for a service that cannot run (CLI-13, 14, 15)."""

from __future__ import annotations

import json
import plistlib
import subprocess
import sys

import pytest
from typer.testing import CliRunner

from yunshu_cli import app, service
from yunshu_engine import paths, settings

runner = CliRunner()


@pytest.fixture
def mac(tmp_path, monkeypatch):
    """A scratch HOME, a launchctl that accepts everything, free ports, a healthy engine."""
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(service, "_instance", None)
    monkeypatch.setattr(service, "_state_dir", None)
    for name in (
        "YUNSHU_MODEL",
        "YUNSHU_MODELS_DIR",
        "YUNSHU_MULTI_MODEL",
        "YUNSHU_AUTH_TOKEN",
        "YUNSHU_CONFIG",
        "YUNSHU_AUTH_DISABLED",  # the suite turns auth off
    ):
        monkeypatch.delenv(name, raising=False)
    state = {"print": "state = running\npid = 1\n"}

    def launchctl(*args):
        out = state["print"] if args[0] == "print" else ""
        return subprocess.CompletedProcess(args, 0, out, "")

    monkeypatch.setattr(service, "_launchctl", launchctl)
    monkeypatch.setattr(service, "_healthy", lambda url: True)
    monkeypatch.setattr("yunshu_cli.serve._check_bind_address", lambda h, p: None)
    return tmp_path, state


def _install(*args):
    return runner.invoke(app, ["--json", "service", "install", *args])


def _engine_plist():
    return plistlib.loads(paths.launch_agent_plist().read_bytes())


@pytest.mark.parametrize("how", ["flagless", "token_only_in_shell"])
def test_open_network_service_is_refused(mac, monkeypatch, how):
    root, _ = mac
    if how == "token_only_in_shell":
        monkeypatch.setenv("YUNSHU_AUTH_TOKEN", "s" * 32)
    r = _install("--models-dir", str(root), "--host", "0.0.0.0")
    assert r.exit_code == 2, r.output
    assert "without authentication" in r.stdout and "s" * 32 not in r.output
    assert not paths.launch_agent_plist().exists()


def test_open_network_service_is_installed_with_a_saved_token_or_on_request(mac):
    root, _ = mac
    r = _install(
        "--models-dir", str(root), "--host", "0.0.0.0", "--allow-unauthenticated"
    )
    assert r.exit_code == 0, r.output
    assert "--allow-unauthenticated" in _engine_plist()["ProgramArguments"]
    saved = settings.user_config_path()
    saved.parent.mkdir(parents=True, exist_ok=True)
    saved.write_text(f'YUNSHU_AUTH_TOKEN = "{"t" * 32}"\n')
    r = _install("--models-dir", str(root), "--host", "0.0.0.0", "--force")
    assert r.exit_code == 0, r.output
    assert "t" * 32 not in paths.launch_agent_plist().read_text()


def test_the_shell_settings_reach_the_service_and_secrets_do_not(mac, monkeypatch):
    root, _ = mac
    monkeypatch.setenv("YUNSHU_MODELS_DIR", str(root))
    monkeypatch.setenv("YUNSHU_AUTH_TOKEN", "s" * 32)
    r = _install("--no-start")
    assert r.exit_code == 0, r.output
    env = _engine_plist()["EnvironmentVariables"]
    assert env["YUNSHU_MODELS_DIR"] == str(root.resolve())
    assert "s" * 32 not in paths.launch_agent_plist().read_text()


def test_model_named_in_the_config_file_is_accepted(mac):
    root, _ = mac
    model = root / "m"
    model.mkdir()
    (model / "config.json").write_text('{"model_type": "qwen3"}')
    (model / "model.safetensors").write_bytes(b"0")
    (model / "tokenizer.json").write_text("{}")
    cfg = root / "y.toml"
    cfg.write_text(f'YUNSHU_MODEL = "{model}"\n')
    r = _install("--config", str(cfg), "--no-start")
    assert r.exit_code == 0, r.output


def test_a_server_that_dies_is_reported_with_its_log(mac, monkeypatch):
    root, state = mac
    monkeypatch.setattr(service, "_healthy", lambda url: False)
    state["print"] = "state = spawn scheduled\n\tlast exit code = 2\n"
    paths.log_dir().mkdir(parents=True)
    service.log_file().write_text("boom: address already in use\n")
    r = _install("--models-dir", str(root))
    assert r.exit_code == 1, r.output
    out = json.loads(r.stdout)["error"]
    assert "exit code 2" in out and "address already in use" in out


def test_a_server_still_loading_is_not_called_healthy(mac, monkeypatch):
    root, _ = mac
    monkeypatch.setattr(service, "_healthy", lambda url: False)
    r = _install("--models-dir", str(root), "--wait", "0")
    assert r.exit_code == 0, r.output
    assert json.loads(r.stdout)["healthy"] is False


def test_a_port_in_use_is_refused_before_anything_is_written(mac, monkeypatch):
    root, _ = mac

    def taken(host, port):
        raise OSError("address already in use")

    monkeypatch.setattr("yunshu_cli.serve._check_bind_address", taken)
    r = _install("--models-dir", str(root))
    assert r.exit_code == 2 and "Cannot listen" in r.stdout, r.output
    assert not paths.launch_agent_plist().exists()
