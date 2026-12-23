"""`gpuq hold --until HH:MM` and `gpuq release`: nothing new starts, running jobs go on, and the time ends it by itself."""

import importlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

DEV = Path(__file__).resolve().parents[2] / "scripts" / "dev"


@pytest.fixture
def q(tmp_path, monkeypatch):
    monkeypatch.setenv("GPUQ_DIR", str(tmp_path / "q"))
    sys.path.insert(0, str(DEV))
    import gpuq as module

    module = importlib.reload(module)
    module.paths.jobs.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(module, "_poke_daemon", lambda: None)
    return module


def at(hour, minute):
    return time.mktime((2026, 12, 23, hour, minute, 0, 0, 0, -1))


def test_until_is_the_next_such_time(q):
    assert q.hold_until("14:30", at(11, 0)) == at(14, 30)
    assert q.hold_until("00:30", at(23, 0)) == at(24, 30)
    for passed in (
        "11:00",
        "10:59",
        "23:30",
    ):  # a time just past is a mistake, not tomorrow
        with pytest.raises(ValueError, match="--tomorrow"):
            q.hold_until(passed, at(11, 0))
    assert q.hold_until("11:00", at(11, 0), tomorrow=True) == at(35, 0)
    for bad in ("25:00", "14:75", "1430", "soon", "-1:30"):
        with pytest.raises(ValueError, match="HH:MM"):
            q.hold_until(bad, at(11, 0))


def test_a_hold_stops_every_start_until_its_time_or_the_release(q, monkeypatch, capsys):
    now = [at(11, 0)]
    monkeypatch.setattr(q.clock, "now", lambda: now[0])
    job = {
        "id": "j",
        "label": "j",
        "state": "pending",
        "priority": 0,
        "submitted": now[0],
        "device": "m5",
        "env": {},
        "cmd": ["true"],
    }
    path = q.paths.jobs / "j.json"

    def claim():
        q._write(path, dict(job))
        return q.gpuq_policy._claim(dict(job), "m5")

    assert q.hold("14:30", "demo") == 0
    out = capsys.readouterr().out
    assert "HOLD until 12-23 14:30, 210 min left (demo)" in out
    assert q.start_block() == "hold" and not claim()
    now[0] = at(14, 30)
    assert q.start_block() is None and claim()  # its time has passed

    now[0] = at(11, 0)
    q.hold("14:30")
    assert not claim()
    assert q.release() == 0 and claim()
    q.release()
    assert "there was no hold" in capsys.readouterr().out


def test_a_script_leaves_the_hold_of_somebody_else_alone(q, monkeypatch, capsys):
    monkeypatch.setattr(q.clock, "now", lambda: at(11, 0))
    until = lambda: q.gpuq_views.hold_state()["until"]  # noqa: E731
    q.hold("12:00", "demo")
    assert q.hold("11:20", "end of the window", owner="window") == 3
    assert q.release(owner="window") == 3
    assert until() == at(12, 0)
    q.release()
    assert q.hold("11:20", owner="window") == 0
    assert q.hold("11:30", owner="window") == 0 and until() == at(11, 30)
    assert q.hold("12:00", "demo") == 0  # a person may replace a script's
    assert q.release(owner="window") == 3 and until() == at(12, 0)


def test_a_bad_time_sets_no_hold(q, capsys):
    assert q.hold("2pm") == 2
    assert "HH:MM" in capsys.readouterr().err and q.start_block() is None


def test_an_unreadable_hold_file_holds_nothing(q):
    (q.paths.root / "hold.json").write_text('{"until": "soon"}')
    assert q.start_block() is None


def test_status_shows_the_hold_and_what_still_runs(q, capsys):
    row = {
        "id": "r1",
        "label": "bench",
        "state": "running",
        "priority": 0,
        "submitted": time.time(),
        "started": time.time(),
        "device": "m5",
        "env": {},
        "cmd": ["true"],
        "pid": os.getpid(),
        "timeout_s": 600,
    }
    q._write(q.paths.jobs / "r1.json", row)
    until = time.strftime("%H:%M", time.localtime(time.time() + 3600))
    assert q.hold(until, "demo") == 0
    capsys.readouterr()
    q.gpuq_views.status()
    out = capsys.readouterr().out
    assert f"{until}," in out and "(demo)" in out and "still running: r1" in out


def test_real_daemon_starts_a_job_only_after_the_release(tmp_path, request):
    """The command line and a real daemon on a queue directory of its own."""
    env = {
        **os.environ,
        "GPUQ_DIR": str(tmp_path / "q"),
        "GPUQ_SERVING_URLS": "",
    }

    def gpuq(*args):
        return subprocess.run(
            [sys.executable, str(DEV / "gpuq.py"), *args],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )

    def stop():
        # exactly the daemon that holds this directory's lock
        held = subprocess.run(
            ["/usr/sbin/lsof", "-t", str(tmp_path / "q" / "daemon.lock")],
            capture_output=True,
            text=True,
        )
        for pid in held.stdout.split():
            os.kill(int(pid), signal.SIGTERM)

    request.addfinalizer(stop)
    until = time.strftime("%H:%M", time.localtime(time.time() + 7200))
    assert gpuq("hold", "--until", until).returncode == 0
    done = gpuq("submit", "--label", "held", "--mem-gb", "0", "--serving-ok", "--", "/usr/bin/true")  # fmt: skip
    assert done.returncode == 0, done.stderr
    record = next((tmp_path / "q" / "jobs").glob("*.json"))
    time.sleep(4)
    assert json.loads(record.read_text())["state"] == "pending"
    assert gpuq("release").returncode == 0
    end = time.time() + 30
    while time.time() < end and json.loads(record.read_text())["state"] != "done":
        time.sleep(0.2)
    assert json.loads(record.read_text())["state"] == "done"
