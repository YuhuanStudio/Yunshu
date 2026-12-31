"""Install, restart, upgrade and remove an isolated instance against a launchctl that behaves like launchd (B-130):
``bootout`` returns while the job is still listed, and a ``bootstrap`` of a listed label fails."""

from __future__ import annotations

import plistlib
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from yunshu_cli import app, service

runner = CliRunner()


class Launchd:
    """Jobs by label. A booted-out job stays listed for ``drain`` more ``print`` calls."""

    def __init__(self, drain: int = 3):
        self.drain = drain
        self.jobs: dict[str, list] = {}  # label -> [plist dict, prints left or None]
        self.calls: list[tuple[str, ...]] = []
        self.kicked: list[str] = []

    def __call__(self, *args):
        self.calls.append(args)
        verb = args[0]
        rc, out, err = 0, "", ""
        if verb == "bootstrap":
            plist = plistlib.loads(Path(args[2]).read_bytes())
            if plist["Label"] in self.jobs:
                rc, err = 5, "Bootstrap failed: 5: Input/output error"
            else:
                self.jobs[plist["Label"]] = [plist, None]
        else:
            label = args[-1].rsplit("/", 1)[-1]
            job = self.jobs.get(label)
            if job is None:
                rc, err = 113, "Could not find service"
            elif verb == "bootout":
                job[1] = self.drain
            elif verb == "kickstart":
                self.kicked.append(label)
            elif verb == "print":
                out = "state = running\npid = 1\n"
                if job[1] is not None:
                    job[1] -= 1
                    if job[1] < 0:
                        del self.jobs[label]
                        rc, out = 113, ""
        return subprocess.CompletedProcess(args, rc, out, err)


@pytest.fixture
def instance(tmp_path, monkeypatch):
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    monkeypatch.setattr(sys, "platform", "darwin")
    launchd = Launchd()
    monkeypatch.setattr(service, "_launchctl", launchd)
    monkeypatch.setattr(service, "_healthy", lambda url: True)
    monkeypatch.setattr("yunshu_cli.serve._check_bind_address", lambda h, p: None)
    monkeypatch.setattr(service.time, "sleep", lambda s: None)
    monkeypatch.setattr(service, "_instance", None)
    monkeypatch.setattr(service, "_state_dir", None)
    base = ["service", "--instance", "dev-up", "--state-dir", str(tmp_path / "dev")]

    def run(*command):
        return runner.invoke(app, [*base, *command])

    def install(port, *extra):
        return run(
            "install",
            "--models-dir",
            str(tmp_path),
            "-p",
            str(port),
            "--console-port",
            "18999",
            *extra,
        )

    return launchd, run, install


def _engine(launchd):
    (plist,) = [j[0] for label, j in launchd.jobs.items() if "console" not in label]
    return plist


def _port(plist):
    args = plist["ProgramArguments"]
    return args[args.index("--port") + 1]


def test_install_restart_upgrade_uninstall(instance):
    launchd, run, install = instance
    r = install(18990)
    assert r.exit_code == 0, r.output
    assert len(launchd.jobs) == 2 and _port(_engine(launchd)) == "18990"

    r = run("restart")
    assert r.exit_code == 0, r.output
    assert len(launchd.kicked) == 2 and len(launchd.jobs) == 2

    # the upgrade: over a running service that takes a while to let go
    r = install(18991, "--force")
    assert r.exit_code == 0, r.output
    assert len(launchd.jobs) == 2 and _port(_engine(launchd)) == "18991"

    r = run("stop")
    assert r.exit_code == 0, r.output
    assert not launchd.jobs
    r = run("start")
    assert r.exit_code == 0, r.output
    assert len(launchd.jobs) == 2

    r = run("uninstall")
    assert r.exit_code == 0, r.output
    assert not launchd.jobs


def test_a_job_that_never_lets_go_is_reported_and_not_replaced(instance, monkeypatch):
    launchd, run, install = instance
    assert install(18990).exit_code == 0
    launchd.drain = 10**9
    clock = iter(range(0, 10**6, 60))
    monkeypatch.setattr(service.time, "monotonic", lambda: next(clock))
    r = install(18991, "--force")
    assert r.exit_code != 0 and "still loaded" in r.output
    assert _port(_engine(launchd)) == "18990"


def test_a_restart_brings_a_0_1_9_agent_up_to_date_and_keeps_its_options(
    instance, tmp_path
):
    """`brew upgrade` removes the interpreter the old file names, and the old file cuts a stop short."""
    launchd, run, install = instance
    assert install(18993, "--host", "0.0.0.0", "--allow-unauthenticated").exit_code == 0
    for file in (tmp_path / "dev").glob("*.plist"):
        plist = plistlib.loads(file.read_bytes())
        plist["ProgramArguments"][0] = "/gone/Cellar/yunshu/0.1.9/libexec/bin/python"
        del plist["ExitTimeOut"]
        file.write_bytes(plistlib.dumps(plist))
        launchd.jobs[plist["Label"]] = [plist, None]
    before = _engine(launchd)["ProgramArguments"]
    result = run("restart")
    assert result.exit_code == 0, result.output
    assert "Outdated" not in result.output
    now = _engine(launchd)
    assert now["ProgramArguments"][0] == service._python()
    assert now["ProgramArguments"][1:] == before[1:]
    assert "0.0.0.0" in now["ProgramArguments"] and now["ExitTimeOut"] > 5
    calls = len(launchd.kicked)
    assert run("restart").exit_code == 0
    assert len(launchd.kicked) == calls + 2  # up to date: only started again


def test_the_host_comes_from_the_settings_file(instance, tmp_path):
    _, _, install = instance
    file = tmp_path / "own.toml"
    file.write_text('YUNSHU_HOST = "0.0.0.0"\n')
    result = install(
        18993, "--config", str(file), "--dry-run", "--allow-unauthenticated"
    )
    assert result.exit_code == 0, result.output
    assert "<string>0.0.0.0</string>" in result.output
