"""`gpuq restart` waits only for local jobs; a running laptop (m3) job makes it refuse (2026-11-26 incident)."""

import importlib.util
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

DEV = Path(__file__).resolve().parents[2] / "scripts/dev"


@pytest.fixture
def q(tmp_path, monkeypatch):
    sys.path.insert(0, str(DEV))
    spec = importlib.util.spec_from_file_location(
        "gpuq_restart_remote_test", DEV / "gpuq.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.time = types.SimpleNamespace(**vars(time))
    for name in ("root", "jobs", "logs"):
        path = tmp_path if name == "root" else tmp_path / name
        monkeypatch.setattr(module.paths, name, path)
        path.mkdir(exist_ok=True)
    monkeypatch.setattr(module, "_ensure_daemon", lambda: None)
    monkeypatch.setattr(module, "_daemon_running", lambda: True)
    monkeypatch.setattr(module, "POLL_S", 0.01)
    return module


def _job(q, jid, device, pid, priority=0, **extra):
    q._write(
        q.paths.jobs / f"{jid}.json",
        {
            "id": jid,
            "label": jid,
            "state": "running",
            "device": device,
            "pid": pid,
            "pid_start": q.proc_start(pid),
            "priority": priority,
            "started": time.time() - 90,
            "submitted": 1,
            "cwd": str(q.paths.root),
            "cmd": ["true"],
            **extra,
        },
    )


@pytest.fixture
def fake_worker():
    """A live process standing in for the laptop job's local ssh transport."""
    proc = subprocess.Popen(["sleep", "30"])
    yield proc.pid
    proc.kill()
    proc.wait()


@pytest.mark.parametrize("priority", [-1, 0, 4])
def test_restart_refuses_while_a_laptop_job_runs(q, fake_worker, priority):
    _job(q, "lap", "m3", fake_worker, priority)
    assert q.restart(max_wait_s=0.2) == 2
    # never drained for a job that cannot end sooner
    assert not (q.paths.root / "drain").exists()


def test_refusal_message_names_the_job(q, fake_worker, capsys):
    _job(q, "lap", "m3", fake_worker)
    q.restart(max_wait_s=0.2)
    out = capsys.readouterr().out
    assert "lap" in out and "--abandon-remote" in out


@pytest.mark.parametrize("priority", [-1, 0, 4])
def test_abandon_remote_waits_for_local_only(q, fake_worker, priority):
    _job(q, "lap", "m3", fake_worker, priority)
    # no local job: no wait at all
    assert q.restart(max_wait_s=0.2, abandon_remote=True) == 0


@pytest.mark.parametrize("priority", [-1, 0, 4])
def test_abandon_remote_still_waits_for_a_local_job(q, fake_worker, priority):
    _job(q, "lap", "m3", fake_worker)
    _job(q, "loc", "m5", fake_worker, priority)
    assert q.restart(max_wait_s=0.2, abandon_remote=True) == 1


def test_remote_job_does_not_extend_the_drain_when_daemon_is_down(
    q, fake_worker, monkeypatch
):
    monkeypatch.setattr(q, "_daemon_running", lambda: False)
    _job(q, "lap", "m3", fake_worker)  # stale record of a dead daemon
    assert q.restart(max_wait_s=0.2) == 0


def test_status_names_the_job_the_drain_waits_on(q, fake_worker, capsys, monkeypatch):
    _job(q, "loc", "m5", fake_worker, label="speed-27b")
    # the flag below is two minutes old, so its writer (this process) must be older than that
    me, real = __import__("os").getpid(), q.proc_start
    monkeypatch.setattr(
        q.gpuq_process, "proc_start", lambda pid: 1.0 if pid == me else real(pid)
    )
    (q.paths.root / "drain").write_text(
        f"{__import__('os').getpid()} {time.time() - 120}"
    )
    q.status()
    out = capsys.readouterr().out
    assert "draining for 2.0 min" in out
    assert "waits for loc (speed-27b, running 1.5 min)" in out


def test_status_drain_ignores_laptop_job(q, fake_worker, capsys):
    _job(q, "lap", "m3", fake_worker)
    (q.paths.root / "drain").write_text(f"{__import__('os').getpid()} {time.time()}")
    q.status()
    assert "no local job is running" in capsys.readouterr().out
