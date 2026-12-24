"""An isolated `service --instance dev-x` owns its own labels and plists and never touches the main
service's (CLI-12)."""

from __future__ import annotations

import plistlib
import subprocess
import sys

import pytest
from typer.testing import CliRunner

from yunshu_cli import app, service
from yunshu_engine import paths

runner = CliRunner()


@pytest.fixture
def machine(tmp_path, monkeypatch):
    """A scratch HOME with the main service installed, and a recorded launchctl."""
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    monkeypatch.setattr(sys, "platform", "darwin")
    calls: list[tuple[str, ...]] = []

    gone: set = set()  # booted out: no longer listed until a bootstrap

    def launchctl(*args):
        calls.append(args)
        if args[0] == "bootout":
            gone.add(args[1])
        elif args[0] == "bootstrap":
            gone.clear()
        elif args[0] == "print" and args[1] in gone:
            return subprocess.CompletedProcess(args, 113, "", "")
        return subprocess.CompletedProcess(args, 0, "state = running\npid = 1\n", "")

    monkeypatch.setattr(service, "_launchctl", launchctl)
    monkeypatch.setattr(service, "_healthy", lambda url: True)
    monkeypatch.setattr("yunshu_cli.serve._check_bind_address", lambda h, p: None)
    monkeypatch.setattr(service, "_instance", None)
    monkeypatch.setattr(service, "_state_dir", None)
    main = [paths.launch_agent_plist(), paths.console_launch_agent_plist()]
    for p in main:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"main")
    return tmp_path, main, calls


@pytest.mark.parametrize("console", [["--console-port", "18991"], ["--no-console"]])
def test_an_instance_never_touches_the_main_service(machine, console):
    root, main, calls = machine
    state = root / "dev"
    base = ["service", "--instance", "dev-x", "--state-dir", str(state)]
    install = [
        "install",
        "--models-dir",
        str(root),
        "-p",
        "18990",
        "--force",
        *console,
    ]
    for command in (
        install,
        ["start"],
        ["status"],
        ["restart"],
        ["stop"],
        install,
        ["uninstall"],
    ):
        r = runner.invoke(app, [*base, *command])
        assert r.exit_code == 0, (command, r.output)
    for p in main:
        assert p.read_bytes() == b"main", p
    assert sorted(p.name for p in main[0].parent.iterdir()) == sorted(
        p.name for p in main
    )
    assert not (root / "Library" / "Logs").exists()
    for args in calls:
        for a in args[1:]:
            if "com.yuhuanstudio" in a:
                assert "dev-x" in a, args


def test_the_instance_console_has_its_own_label_log_and_history(machine):
    root, _, _ = machine
    state = root / "dev"
    r = runner.invoke(
        app,
        [
            *("--json", "service", "--instance", "dev-x", "--state-dir", str(state)),
            *("install", "--models-dir", str(root), "-p", "18990"),
            *("--console-port", "18991", "--no-start"),
        ],
    )
    assert r.exit_code == 0, r.output
    label = paths.CONSOLE_SERVICE_LABEL + ".dev-x"
    plist = plistlib.loads((state / f"{label}.plist").read_bytes())
    assert plist["Label"] == label
    assert plist["StandardOutPath"] == str(state.resolve() / "console.log")
    assert plist["EnvironmentVariables"]["YUNSHU_CONSOLE_DB"] == str(
        state.resolve() / "console-history.sqlite"
    )


def test_an_instance_console_may_not_use_the_main_console_port(machine):
    root, main, calls = machine
    r = runner.invoke(
        app,
        [
            *("service", "--instance", "dev-x", "--state-dir", str(root / "dev")),
            *("install", "--models-dir", str(root), "-p", "18990"),
        ],
    )
    assert r.exit_code == 2 and "--console-port" in r.output
    assert calls == [] and not (root / "dev").exists()
