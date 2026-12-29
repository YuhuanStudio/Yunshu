"""A pid alone does not name a process: after a reboot it belongs to somebody else. The queue signals, stops and waits only for
the process it started itself (pid + kernel start time)."""

import importlib.util
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

DEV = Path(__file__).resolve().parents[2] / "scripts/dev"


@pytest.fixture
def q(tmp_path, monkeypatch):
    sys.path.insert(0, str(DEV))
    spec = importlib.util.spec_from_file_location("gpuq_identity_test", DEV / "gpuq.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in ("root", "jobs", "logs"):
        path = tmp_path if name == "root" else tmp_path / name
        monkeypatch.setattr(module.paths, name, path)
        path.mkdir(exist_ok=True)
    monkeypatch.setattr(module, "_ensure_daemon", lambda: None)
    return module


@pytest.fixture
def stranger():
    """A live process the queue did not start; reaped as soon as it dies, so a killed one is not a zombie."""
    proc = subprocess.Popen(["sleep", "60"], start_new_session=True)
    waiter = threading.Thread(target=proc.wait, daemon=True)
    waiter.start()
    yield proc
    if proc.returncode is None:
        proc.kill()
    waiter.join(10)


def _record(q, jid, **kw):
    job = {
        "id": jid,
        "label": jid,
        "device": "m5",
        "state": "running",
        "priority": 0,
        "timeout_s": 60,
        "stall_s": 600,
        "cmd": ["true"],
        "cwd": str(q.paths.root),
        "env": {},
        "submitted": 1.0,
        "started": time.time() - 86400,
        **kw,
    }
    path = q.paths.jobs / f"{jid}.json"
    q._write(path, job)
    return job, path


def _signals(q, monkeypatch):
    """Every signal the queue sends, still delivered."""
    sent = []
    killpg, kill = os.killpg, os.kill
    monkeypatch.setattr(q.os, "killpg", lambda p, s: (sent.append(s), killpg(p, s)))
    monkeypatch.setattr(
        q.os, "kill", lambda p, s: (sent.append(s) if s else None, kill(p, s))
    )
    return sent


def test_the_start_time_names_one_process(q, stranger):
    start = q.proc_start(stranger.pid)
    assert start is not None and start == q.proc_start(stranger.pid)
    assert q.job_owned({"pid": stranger.pid, "pid_start": start})
    assert not q.job_owned({"pid": stranger.pid, "pid_start": start - 1})
    assert not q.job_owned({"pid": stranger.pid})
    assert q.proc_start(None) is None and q.proc_start(0) is None
    stranger.kill()
    for _ in range(200):
        if stranger.returncode is not None:
            break
        time.sleep(0.05)
    assert q.proc_start(stranger.pid) is None


@pytest.mark.parametrize("extra", [{}, {"cancel": True}, {"paused": True}])
@pytest.mark.parametrize("recorded", [True, False])
def test_a_process_that_got_the_jobs_pid_is_never_touched(
    q, stranger, monkeypatch, extra, recorded
):
    """The record is a day old and past its deadline; its pid now belongs to another process."""
    sent = _signals(q, monkeypatch)
    if extra.get("paused"):
        extra = {**extra, "pauses": [[time.time() - 80000, None]]}
    old = {"pid_start": q.proc_start(stranger.pid) - 86400} if recorded else {}
    job, path = _record(q, "reused", pid=stranger.pid, **old, **extra)
    q._adopt(job, path)
    assert q._read(path)["state"] == "lost"
    assert sent == [] and stranger.returncode is None


def test_our_own_job_is_still_ended_at_its_deadline(q, stranger, monkeypatch):
    sent = _signals(q, monkeypatch)
    job, path = _record(
        q, "ours", pid=stranger.pid, pid_start=q.proc_start(stranger.pid)
    )
    q._adopt(job, path)
    assert q._read(path)["state"] == "timeout"
    assert sent[0] == signal.SIGINT


@pytest.mark.parametrize("end", ["deadline", "cancel", "paused"])
def test_a_record_of_the_old_version_is_watched_and_then_given_up(
    q, stranger, monkeypatch, end
):
    """No start time in the record: the process may be the job's (it started with it), but that is no proof."""
    sent = _signals(q, monkeypatch)
    monkeypatch.setattr(q, "_priority_step", lambda *a: pytest.fail("may pause"))
    kw = {
        "deadline": {"timeout_s": 0},
        "cancel": {"cancel": True},
        "paused": {"paused": True, "pauses": [[time.time(), None]]},
    }[end]
    job, path = _record(q, "old", pid=stranger.pid, **{"started": time.time(), **kw})
    monkeypatch.setattr(q.gpuq_process, "proc_start", lambda pid: job["started"])
    q._adopt(job, path)
    saved = q._read(path)
    assert saved["state"] == "lost" and str(stranger.pid) in saved["error"]
    assert sent == [] and stranger.returncode is None


def test_a_record_of_the_old_version_ends_normally(q, monkeypatch):
    monkeypatch.setattr(q.gpuq_process, "proc_start", lambda pid: None)
    job, path = _record(q, "old-done", pid=4242)
    (q.paths.logs / "old-done.rc").write_text("0")
    q._adopt(job, path)
    assert q._read(path)["state"] == "done"


def test_a_runner_error_kills_only_the_jobs_own_process(q, stranger, monkeypatch):
    sent = _signals(q, monkeypatch)

    def broken(job, path, gate):
        raise OSError("disk full")

    monkeypatch.setattr(q, "_run_one", broken)
    job, path = _record(q, "err", pid=stranger.pid, pid_start=1.0)
    q._execute(job, path, q.ServingGate())
    assert q._read(path)["state"] == "failed"
    assert sent == [] and stranger.returncode is None


def test_the_running_record_carries_the_start_time(q):
    job, path = _record(q, "real", state="pending", cmd=["sleep", "0.2"])
    q._run_one(job, path)
    assert job["state"] == "done" and job["pid_start"] >= job["started"] - 1


def test_restart_never_signals_a_process_that_is_not_the_daemon(
    q, stranger, monkeypatch, capsys
):
    sent = _signals(q, monkeypatch)
    lock = q.paths.root / "daemon.lock"
    lock.write_text(str(stranger.pid))  # left by a daemon that is dead
    monkeypatch.setattr(q, "_daemon_running", lambda: False)
    assert q.restart(max_wait_s=1) == 0
    # a new daemon holds the lock but has not written its pid yet
    monkeypatch.setattr(q, "_daemon_running", lambda: True)
    assert q.restart(max_wait_s=1) == 1
    assert "nothing was signalled" in capsys.readouterr().out
    assert sent == [] and stranger.returncode is None


@pytest.mark.skipif(
    sys.platform != "darwin", reason="start times are wall clock on macOS only"
)
def test_a_stale_drain_flag_whose_pid_was_reused_does_not_stop_the_queue(q, stranger):
    flag = q.paths.root / "drain"
    flag.write_text(f"{stranger.pid} {time.time() - 86400}")
    assert not q._draining()
    flag.write_text(f"{stranger.pid} {time.time() + 1}")
    assert q._draining()


def test_the_laptop_stop_checks_whose_process_it_is(q, tmp_path):
    """Runs the shell that `Remote.stop` sends, here: a stranger behind the pid file survives, the job's supervisor does not."""
    import gpuq_remote

    remote = object.__new__(gpuq_remote.Remote)
    remote.pidfile, remote.log = str(tmp_path / "x.pid"), subprocess.DEVNULL
    remote.ssh_cmd = lambda script: ["/bin/bash", "-c", script]
    code = "import time; time.sleep(60)"
    for args, survives in (([], True), ([remote.pidfile], False)):
        proc = subprocess.Popen(
            [sys.executable, "-c", code, *args], start_new_session=True
        )
        waiter = threading.Thread(target=proc.wait, daemon=True)
        waiter.start()
        try:
            Path(remote.pidfile).write_text(str(proc.pid))
            remote.stop()
            waiter.join(0 if survives else 10)
            assert (proc.returncode is None) is survives
        finally:
            if proc.returncode is None:
                proc.kill()
            waiter.join(10)


def test_restart_replaces_the_running_daemon(tmp_path):
    """Through the real CLI: afterwards another daemon holds the lock."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GPUQ")}
    env.update(
        GPUQ_DIR=str(tmp_path),
        GPUQ_M3_IDLE_S="0",
        GPUQ_MACHINE_LOCK=str(tmp_path / "machine.lock"),
    )
    lock = tmp_path / "daemon.lock"

    def cli(*args):
        return subprocess.run(
            [sys.executable, str(DEV / "gpuq.py"), *args],
            env=env,
            capture_output=True,
            text=True,
            timeout=90,
        )

    def daemon_pid(other_than=""):
        end = time.time() + 60
        while time.time() < end:
            pid = lock.read_text().strip() if lock.exists() else ""
            if pid and pid != other_than:
                return pid
            time.sleep(0.1)
        raise AssertionError(f"no new daemon; the lock names {pid!r}")

    pid = ""
    try:
        assert (
            cli("submit", "--label", "x", "--mem-gb", "0", "--", "true").returncode == 0
        )
        pid = daemon_pid()
        done = cli("restart")
        assert done.returncode == 0, done.stdout + done.stderr
        pid = daemon_pid(other_than=pid)
        os.kill(int(pid), 0)
    finally:
        if pid:
            os.kill(int(pid), signal.SIGTERM)


@pytest.mark.parametrize("old", [True, False])
def test_a_restart_waits_for_a_paused_job_the_next_daemon_could_not_continue(
    q, stranger, monkeypatch, old
):
    monkeypatch.setattr(q, "POLL_S", 0.01)
    start = {} if old else {"pid_start": q.proc_start(stranger.pid)}
    now = {"started": time.time(), "paused": True, "pauses": [[time.time(), None]]}
    _record(q, "paused", pid=stranger.pid, **now, **start)
    assert q.restart(max_wait_s=0.2) == (1 if old else 0)


def _unreadable(q, monkeypatch, readings):
    """The start time cannot be read for the first ``readings`` calls (None: never)."""
    real, left = q.proc_start, [readings]

    def read(pid):
        if left[0] is None or left[0] > 0:
            left[0] = left[0] and left[0] - 1
            return None
        return real(pid)

    monkeypatch.setattr(q.gpuq_process, "proc_start", read)
    monkeypatch.setattr(q, "proc_start", read)


def test_a_failed_reading_neither_loses_nor_kills_a_healthy_job(
    q, stranger, monkeypatch
):
    job, path = _record(
        q, "ours", pid=stranger.pid, pid_start=q.proc_start(stranger.pid)
    )
    job["started"], job["timeout_s"] = time.time(), 600
    q._write(path, job)
    sent = _signals(q, monkeypatch)
    _unreadable(q, monkeypatch, 3)
    follow = threading.Thread(target=q._adopt, args=(job, path), daemon=True)
    follow.start()
    follow.join(4)
    assert follow.is_alive() and stranger.returncode is None and sent == []
    (q.paths.logs / "ours.rc").write_text("0")
    stranger.terminate()
    follow.join(30)
    assert not follow.is_alive() and q._read(path)["state"] == "done"


def test_unknown_waits_and_a_dead_or_foreign_process_does_not(q, stranger, monkeypatch):
    mine = {"pid": stranger.pid, "pid_start": q.proc_start(stranger.pid), "started": 1}
    _unreadable(q, monkeypatch, None)
    assert q.job_alive(mine) and not q.job_owned(mine)
    _record(q, "run", **mine)
    monkeypatch.setattr(q, "POLL_S", 0.01)
    assert q.restart(max_wait_s=0.2) == 1

    def denied(pid, sig):
        raise PermissionError

    with monkeypatch.context() as m:
        m.setattr(q.os, "kill", denied)
        assert not q.job_alive(mine)  # another user's process is not ours
    assert not q.job_alive({**mine, "pid": 99999999})
    zombie = subprocess.Popen(["true"])
    time.sleep(0.5)
    assert not q.job_alive({**mine, "pid": zombie.pid})
    zombie.wait()


def test_a_paused_job_stays_paused_until_it_can_be_continued(q, stranger, monkeypatch):
    start = q.proc_start(stranger.pid)
    job, path = _record(
        q, "p", pid=stranger.pid, pid_start=start, pauses=[[1.0, None]], paused=True
    )
    pauser = q.Pauser(job, path)
    sent = _signals(q, monkeypatch)
    _unreadable(q, monkeypatch, 2)
    pauser.resume(2.0)
    assert pauser.paused and sent == []
    pauser.resume(3.0)
    assert not pauser.paused and sent == [signal.SIGCONT]


def test_a_start_time_unread_at_launch_is_read_again(q, monkeypatch, capsys):
    _unreadable(q, monkeypatch, 1)
    job, path = _record(q, "real", state="pending", cmd=["sleep", "3"])
    q._run_one(job, path)
    assert job["state"] == "done" and q._read(path)["pid_start"] is not None
    assert "start time unread at launch" in capsys.readouterr().out
