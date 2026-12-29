"""A record that says running but has no pid (the daemon died while it started the job) is lost by itself: it never ends the
daemon, and the jobs behind it run."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tests.unit.test_gpuq_process_identity import (  # noqa: F401
    _record,
    _signals,
    q,
)

GPUQ = Path(__file__).resolve().parents[2] / "scripts/dev/gpuq.py"


def _env(root):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GPUQ")}
    return {
        **env,
        "GPUQ_DIR": str(root),
        "GPUQ_M3_IDLE_S": "0",
        "GPUQ_MACHINE_LOCK": str(Path(root) / "machine.lock"),
    }


def test_a_new_daemon_survives_the_record_and_runs_the_next_job(q):  # noqa: F811
    _, lost = _record(q, "nopid", pid=None)
    _, waiting = _record(q, "next", state="pending", submitted=time.time())
    with subprocess.Popen(
        [sys.executable, str(GPUQ), "_daemon"],
        env=_env(q.paths.root),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ) as daemon:
        try:
            end = time.time() + 60
            while time.time() < end and daemon.poll() is None:
                if q._read(waiting).get("state") == "done":
                    break
                time.sleep(0.1)
            assert daemon.poll() is None, "the daemon ended"
            assert q._read(waiting)["state"] == "done"
            assert q._read(lost)["state"] == "lost"
            assert "submit it again" in q._read(lost)["error"]
        finally:
            daemon.kill()


@pytest.mark.parametrize("this_version", [True, False])
def test_the_command_that_already_ran_is_ended_only_when_it_is_provably_ours(
    q,  # noqa: F811
    this_version,
):
    job, path = _record(
        q, "half", pid=None, **({"starting": True} if this_version else {})
    )
    env = {**os.environ, "GPUQ_RC": str(q.paths.logs / "half.rc")}
    child = subprocess.Popen(
        [sys.executable, "-c", "print(1, flush=True); import time; time.sleep(60)"],
        env=env,
        stdout=subprocess.PIPE,
    )
    try:
        child.stdout.readline()  # it runs, with its environment in the process table
        q._adopt(job, path)
        saved = q._read(path)
        assert saved["state"] == "lost"
        if this_version:
            assert saved["reaped_pids"] == [child.pid]
            assert child.wait(timeout=10) != 0
        else:
            assert child.poll() is None and str(child.pid) in saved["error"]
    finally:
        child.stdout.close()
        child.kill()
        child.wait(timeout=10)


def test_an_adoption_error_costs_one_job(q, monkeypatch, capsys):  # noqa: F811
    job, path = _record(q, "bad", pid=4242)

    def broken(*a):
        raise OSError("disk full")

    q._adopt_safely(broken, job, path, q.ServingGate())
    assert q._read(path)["state"] == "lost" and "disk full" in q._read(path)["error"]
    assert "adoption error bad" in capsys.readouterr().out


def test_a_restart_waits_for_a_job_that_is_being_started(q, monkeypatch):  # noqa: F811
    monkeypatch.setattr(q, "POLL_S", 0.01)
    _record(q, "starting", pid=None, starting=True)
    monkeypatch.setattr(q, "_daemon_running", lambda: True)
    assert q.restart(max_wait_s=0.2) == 1
    # no daemon runs: nobody is starting it, the record is only left over
    monkeypatch.setattr(q, "_daemon_running", lambda: False)
    assert q.restart(max_wait_s=0.2) == 0


def test_nothing_is_claimed_once_a_restart_drains(q):  # noqa: F811
    job, path = _record(q, "late", state="pending")
    (q.paths.root / "drain").write_text(f"{os.getpid()} {time.time()}")
    assert not q._claim(dict(job), "m5")
    (q.paths.root / "drain").unlink()
    assert q._claim(dict(job), "m5")
    assert json.loads(path.read_text())["starting"] is True
