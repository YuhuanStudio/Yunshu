"""`service install` must not report success for a service that cannot run (CLI-13, 14, 15)."""

from __future__ import annotations

import json
import os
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
    for name in [n for n in os.environ if n.startswith("YUNSHU_")]:
        monkeypatch.delenv(name)  # the suite's own settings are not the user's shell
    state = {"print": "state = running\npid = 1\n"}

    gone: set = set()  # booted out: no longer listed until a bootstrap

    def launchctl(*args):
        if args[0] == "bootout":
            gone.add(args[1])
        elif args[0] == "bootstrap":
            gone.clear()
        elif args[0] == "print" and args[1] in gone:
            return subprocess.CompletedProcess(args, 113, "", "")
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


def test_the_shell_settings_are_saved_to_the_config_file(mac, monkeypatch):
    root, _ = mac
    monkeypatch.setenv("YUNSHU_MODELS_DIR", str(root))
    monkeypatch.setenv("YUNSHU_AUTH_TOKEN", "s" * 32)
    r = _install("--no-start")
    assert r.exit_code == 0, r.output
    assert not any(
        k.startswith("YUNSHU_") for k in _engine_plist()["EnvironmentVariables"]
    )
    saved = settings.user_config_path().read_text()
    assert settings.load_config_file(settings.user_config_path()) == {
        "YUNSHU_MODELS_DIR": str(root.resolve())
    }
    assert "s" * 32 not in saved + paths.launch_agent_plist().read_text()
    assert json.loads(r.stdout)["config_added"] == ["YUNSHU_MODELS_DIR"]


def test_the_config_file_keeps_what_it_had_and_wins(mac, monkeypatch):
    root, _ = mac
    path = settings.user_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    old = f'# mine\n[server]\nmodels_dir = "{root}"  # keep\n'
    path.write_text(old)
    monkeypatch.setenv("YUNSHU_MODELS_DIR", "/elsewhere")
    monkeypatch.setenv("YUNSHU_QUEUE_LIMIT", "3")
    r = _install("--no-start")
    assert r.exit_code == 0, r.output
    assert path.read_text().startswith(old)
    got = settings.load_config_file(path)
    assert got["YUNSHU_MODELS_DIR"] == str(root) and got["YUNSHU_QUEUE_LIMIT"] == "3"
    assert json.loads(r.stdout)["not_copied"] == ["YUNSHU_MODELS_DIR"]


@pytest.mark.parametrize(
    "name",
    [
        "YUNSHU_AUTH_DISABLED",
        "YUNSHU_HOST",
        "YUNSHU_CONSOLE_HOST",
        "YUNSHU_AGENT_ROOTS",
        "YUNSHU_TRUST_REMOTE_CODE",
        "YUNSHU_CODE_EXECUTION",
        "YUNSHU_ALLOW_LOCAL_FILES",
        "YUNSHU_CORS_ORIGINS",
    ],
)
def test_a_setting_that_lowers_protection_needs_an_explicit_set(mac, monkeypatch, name):
    root, _ = mac
    monkeypatch.setenv(name, "*" if name.endswith("ORIGINS") else "1")
    r = runner.invoke(
        app, ["service", "install", "--models-dir", str(root), "--no-start"]
    )
    assert r.exit_code == 0, r.output
    assert name in r.output and "--set" in r.output
    assert name not in paths.launch_agent_plist().read_text()
    saved = settings.user_config_path()
    assert not saved.exists() or name not in saved.read_text()
    # a host named with --set is the host: open to others, it wants a key or this word
    value = "0.0.0.0" if name == "YUNSHU_HOST" else "1"
    r = _install(
        *("--models-dir", str(root), "--no-start", "--force"),
        *("--allow-unauthenticated", "--set", f"{name}={value}"),
    )
    assert f"{name}={value}" in _engine_plist()["ProgramArguments"]


def test_dry_run_and_an_instance_write_no_config(mac, monkeypatch):
    root, _ = mac
    monkeypatch.setenv("YUNSHU_MODELS_DIR", str(root))
    r = runner.invoke(app, ["service", "install", "--dry-run"])
    assert r.exit_code == 0 and "Would add" in r.output, r.output
    r = runner.invoke(
        app,
        [
            *("service", "--instance", "dev-x", "--state-dir", str(root / "dev")),
            *("install", "--models-dir", str(root), "-p", "18990", "--no-console"),
            "--no-start",
        ],
    )
    assert r.exit_code == 0, r.output
    assert not settings.user_config_path().exists()


@pytest.mark.parametrize("read_before", [False, True])
def test_a_broken_config_file_is_an_error_not_a_traceback(
    mac, monkeypatch, read_before
):
    root, _ = mac
    monkeypatch.setattr(settings, "_file_values", {} if read_before else None)
    monkeypatch.setattr(settings, "_file_checked", None)
    path = settings.user_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("models_dir = [\n")
    r = _install("--models-dir", str(root), "--no-start")
    assert r.exit_code == 2, (r.output, r.exception)
    assert "Cannot read" in r.stdout
    assert (
        path.read_text() == "models_dir = [\n"
        and not paths.launch_agent_plist().exists()
    )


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


@pytest.mark.parametrize("engine_only", [False, True])
def test_restart_covers_the_console_too(mac, monkeypatch, engine_only):  # B-084
    calls = []
    real = service._launchctl

    def record(*args):
        calls.append(args)
        return real(*args)

    monkeypatch.setattr(service, "_launchctl", record)
    flags = ["--engine-only"] if engine_only else []
    r = runner.invoke(app, ["service", "restart", *flags])
    assert r.exit_code == 0, r.output
    kicked = [a[-1] for a in calls if a[0] == "kickstart"]
    assert kicked[-1].endswith(paths.SERVICE_LABEL)
    assert any(t.endswith(paths.CONSOLE_SERVICE_LABEL) for t in kicked) != engine_only


def test_a_homebrew_interpreter_is_named_by_its_opt_link(monkeypatch, tmp_path):
    cellar = tmp_path / "Cellar/yunshu/0.1.9/libexec/bin/python"
    opt = tmp_path / "opt/yunshu/libexec/bin/python"
    for f in (cellar, opt):
        f.parent.mkdir(parents=True)
        f.write_text("")
    monkeypatch.setattr(sys, "executable", str(cellar))
    assert service.serve_args("m", None, "127.0.0.1", 8000, None, [])[0] == str(opt)
    assert service.console_args("127.0.0.1", 8000, 8100, None)[0] == str(opt)
