"""Stall guard on adopted jobs, and `gpuq restart` after a reboot (2026-11-14 incidents)."""

import importlib.util
import signal
import time
import types
from pathlib import Path

import pytest

DEV = Path(__file__).resolve().parents[2] / "scripts/dev"


@pytest.fixture
def q(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("gpuq_stall_test", DEV / "gpuq.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.time = types.SimpleNamespace(**vars(time))
    for name, path in (
        ("ROOT", tmp_path),
        ("JOBS", tmp_path / "jobs"),
        ("LOGS", tmp_path / "logs"),
    ):
        monkeypatch.setattr(module.paths, name.lower(), path)
        path.mkdir(exist_ok=True)
    monkeypatch.setattr(module, "_ensure_daemon", lambda: None)
    return module


def _adopt_with_clock(q, monkeypatch, *, grow, stall_s, steps=40):
    # 40 virtual 5 s polls = 200 s, over three 60 s stall windows, with the real adoption loop; 400 polls (2000 s) only
    # repeated the same per-poll sampling (about 10 s of wall time for each of the two long tests).
    clock = [1000.0]
    sent = []
    log = q.paths.logs / "j.log"
    log.write_text("start\n")

    def sleep(_):
        clock[0] += 5
        if grow:
            with open(log, "a") as f:
                f.write(".")

    monkeypatch.setattr(q.clock, "now", lambda: clock[0])
    monkeypatch.setattr(q.time, "sleep", sleep)
    monkeypatch.setattr(q.os, "killpg", lambda pid, sig: sent.append(sig))
    # the finished job's group sweep looks pid 123 up in the real process table: a hosted runner has a group 123 of its own
    monkeypatch.setattr(q, "_sweep_group", lambda pgid, grace_s=10.0: [])
    monkeypatch.setattr(
        q,
        "job_alive",
        lambda job: signal.SIGINT not in sent and clock[0] < 1000 + steps * 5,
    )
    monkeypatch.setattr(q, "job_owned", lambda job: True)
    job = {
        "id": "j",
        "pid": 123,
        "pid_start": 990.0,
        "started": 990,
        "state": "running",
        "timeout_s": 10**6,
        "stall_s": stall_s,
    }
    path = q.paths.jobs / "j.json"
    q._write(path, job)
    q._adopt(job, path)
    return job, sent


def test_adopted_job_with_silent_log_is_stalled(q, monkeypatch):
    job, sent = _adopt_with_clock(q, monkeypatch, grow=False, stall_s=60)
    assert job["state"] == "stalled"
    assert sent[0] == signal.SIGINT
    assert "stalled: no output for 1 min" in (q.paths.logs / "j.log").read_text()


def test_adopted_job_that_keeps_printing_is_not_stalled(q, monkeypatch):
    job, sent = _adopt_with_clock(q, monkeypatch, grow=True, stall_s=60)
    assert sent == []
    assert job["state"] == "lost"  # ended without an rc file, never "stalled"


def test_stall_zero_disables_the_guard(q, monkeypatch):
    job, sent = _adopt_with_clock(q, monkeypatch, grow=False, stall_s=0)
    assert sent == []


def test_restart_ignores_running_jobs_with_dead_pid(q, monkeypatch):
    q._write(
        q.paths.jobs / "orphan.json",
        {
            "id": "orphan",
            "label": "orphan",
            "state": "running",
            "pid": 999999,
            "submitted": 1,
            "cwd": str(q.paths.root),
            "cmd": ["true"],
        },
    )
    monkeypatch.setattr(q, "job_alive", lambda job: False)
    monkeypatch.setattr(q, "POLL_S", 0.01)
    assert q.restart(max_wait_s=1) == 0


def test_restart_still_waits_for_a_live_running_job(q, monkeypatch):
    q._write(
        q.paths.jobs / "live.json",
        {
            "id": "live",
            "label": "live",
            "state": "running",
            "pid": 4242,
            "submitted": 1,
            "cwd": str(q.paths.root),
            "cmd": ["true"],
        },
    )
    monkeypatch.setattr(q, "job_alive", lambda job: job["pid"] == 4242)
    monkeypatch.setattr(q, "POLL_S", 0.01)
    assert q.restart(max_wait_s=0.2) == 1


def test_status_hints_when_daemon_down(q, monkeypatch, capsys):
    monkeypatch.setattr(q, "_daemon_running", lambda: False)
    q.status()
    assert "daemon is down" in capsys.readouterr().out
