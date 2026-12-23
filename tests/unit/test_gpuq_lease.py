"""gpuq as a client of the server's leases: real jobs that only sleep, the real routes behind a real socket."""

import importlib.util
import json
import signal
import socket
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest

REPO = Path(__file__).resolve().parents[2]
GB = 10**9
SLEEP = [sys.executable, "-c", "import time; print('up', flush=True); time.sleep(60)"]
SHORT = [sys.executable, "-c", "print('ran', flush=True)"]


def until(check, timeout=15.0):
    end = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.02)


def stopped(pid):
    return psutil.Process(pid).status() == psutil.STATUS_STOPPED


class Server:
    """The lease routes and loop of the gateway, without a model; the test says what is served and what is free."""

    def __init__(self, tmp_path, monkeypatch):
        import uvicorn
        from fastapi import FastAPI

        from yunshu_engine.external_jobs import ExternalJobs
        from yunshu_engine.serving.work_scheduler import Presence
        from yunshu_gateway import job_leases
        from yunshu_gateway.routers.yunshu import leases as routes
        from yunshu_gateway.security import key_store

        monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)
        key_store.configure(tmp_path / "keys.json")
        self.presence = Presence()
        monkeypatch.setattr(job_leases, "PRESENCE", self.presence)
        monkeypatch.setattr(job_leases, "TICK_S", 0.05)
        self.requests, self.room = [], 100 * GB
        monkeypatch.setattr(job_leases, "any_request", lambda: bool(self.requests))
        ledger = SimpleNamespace(
            background_room=lambda: self.room,
            register_running_source=lambda *a: None,
            unregister_running_source=lambda *a: None,
            admission=lambda: SimpleNamespace(
                host=lambda: SimpleNamespace(total=128 * GB),
                reserve=6 * GB,
                forget=lambda: None,
            ),
        )
        self.jobs = ExternalJobs(
            tmp_path / "leases.json", resume_s=0.3, regrant_s=0.5, grace_s=1.0
        )
        self.loop = job_leases.LeaseLoop(self.jobs, ledger)
        app = FastAPI()
        app.include_router(routes.router, prefix="/v1")
        app.state.job_leases = self.loop

        @app.get("/v1/yunshu/status")
        async def status():
            return {"requests": {"active": len(self.requests), "queued": 0}}

        @app.on_event("startup")
        async def up():
            self.task = self.loop.start()

        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        self.url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        self.uvicorn = uvicorn.Server(uvicorn.Config(app, log_level="error"))
        self.thread = threading.Thread(
            target=self.uvicorn.run, kwargs={"sockets": [sock]}, daemon=True
        )
        self.thread.start()
        until(lambda: self.uvicorn.started)

    def close(self):
        self.uvicorn.should_exit = True
        self.thread.join(10)
        self.loop.stop()


@pytest.fixture
def server(tmp_path, monkeypatch):
    pytest.importorskip("uvicorn")
    s = Server(tmp_path, monkeypatch)
    yield s
    s.close()


@pytest.fixture
def q(tmp_path, monkeypatch, server):
    spec = importlib.util.spec_from_file_location(
        "gpuq_lease_test", REPO / "scripts/dev/gpuq.py"
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    root = tmp_path / "q"
    for name in ("jobs", "logs", "tmp"):
        (root / name).mkdir(parents=True)
    monkeypatch.setattr(m.paths, "root", root)
    monkeypatch.setattr(m.paths, "jobs", root / "jobs")
    monkeypatch.setattr(m.paths, "logs", root / "logs")
    monkeypatch.setattr(m.paths, "tmps", root / "tmp", raising=False)
    monkeypatch.setattr(m, "POLL_S", 0.05)
    monkeypatch.setattr(m, "CPU_TICK_S", 0.05)
    monkeypatch.setattr(m.gpuq_lease, "GRANT_S", 1.5)
    old = signal.getsignal(signal.SIGINT)
    if old is signal.SIG_IGN:
        signal.signal(signal.SIGINT, signal.SIG_DFL)
    m.gate = m.ServingGate()
    m.gate.configure({"urls": [server.url], "ledger": True, "poll_s": 0.05})
    yield m
    signal.signal(signal.SIGINT, old)


def job(q, jid, cmd, **kw):
    j = {
        "id": jid, "label": jid, "cmd": cmd, "cwd": str(REPO), "env": {"PATH": "/usr/bin:/bin"},
        "timeout_s": 60, "stall_s": 60, "priority": 0, "state": "pending", "mem_gb": 1,
        "submitted": time.time(), "device": "m5", **kw,
    }  # fmt: skip
    q._write(q.paths.jobs / f"{jid}.json", j)
    return j


def read(q, jid):
    return q._read(q.paths.jobs / f"{jid}.json")


def up(q, jid):
    log = q.paths.logs / f"{jid}.log"
    return log.exists() and "up" in log.read_text()


def run(q, j):
    t = threading.Thread(
        target=q._execute, args=(j, q.paths.jobs / f"{j['id']}.json", q.gate)
    )
    t.start()
    return t


def test_a_job_runs_under_a_lease_and_gives_it_back(q, server):
    j = job(q, "one", SHORT)
    run(q, j).join(20)
    done = read(q, "one")
    assert done["state"] == "done" and done["rc"] == 0
    (lease,) = server.jobs.leases()
    assert lease.state == "ended" and lease.bytes == GB
    assert "ran" in (q.paths.logs / "one.log").read_text()


def test_nothing_runs_before_the_grant(q, server):
    """The room was gone between the choice and the start: the job goes back, and not one command of it ran."""
    server.room = 0
    j = job(q, "late", ["/usr/bin/touch", str(q.paths.root / "ran")])
    run(q, j).join(20)
    back = read(q, "late")
    assert back["state"] == "pending" and back["waiting"] == "idle"
    assert "lease_id" not in back and "pid" not in back
    assert not (q.paths.root / "ran").exists()
    assert all(x.state == "ended" for x in server.jobs.leases())
    server.room = 100 * GB
    run(q, back).join(20)
    assert read(q, "late")["state"] == "done" and (q.paths.root / "ran").exists()


def test_the_server_says_which_job_may_start(q, server, monkeypatch):
    small, big = job(q, "small", SHORT), job(q, "big", SHORT, mem_gb=60)
    cpu = job(q, "cpu", SHORT, serving_ok=True)
    timing = job(q, "timing", SHORT, quiet=True)
    server.room = 10 * GB

    def ask(j):
        q.gate._ledger = None
        return q.gpuq_policy._blocker(j, q.gate, cpu=False)

    assert (ask(small), ask(big)) == (None, "mem")
    server.requests.append(1)  # a background request: only a measurement minds
    assert (ask(small), ask(timing)) == (None, "idle")
    server.requests.clear()
    with server.presence.enter():
        until(lambda: ask(small) == "idle")
        assert ask(cpu) is None
    q.gate.configure({"urls": ["http://127.0.0.1:9"], "ledger": True})
    assert ask(small) == "server"  # nobody to ask: nothing starts
    assert q._admit([small, big], q.gate) is None
    assert read(q, "small")["waiting"] == "server"


def test_a_request_stops_the_job_and_the_record_shows_it(q, server):
    j = job(q, "gpu", SLEEP, quiet=True)
    time.sleep(0.6)  # a measurement needs a quiet server
    t = run(q, j)
    until(lambda: up(q, "gpu"))
    pid = read(q, "gpu")["pid"]
    server.requests.append(1)
    with server.presence.enter():
        until(lambda: read(q, "gpu").get("paused"))
        assert stopped(pid) and read(q, "gpu")["pause_reason"] == "serving"
    server.requests.clear()
    until(lambda: not read(q, "gpu")["paused"])
    until(lambda: not stopped(pid))
    q._patch_job(q.paths.jobs / "gpu.json", cancel=True)
    t.join(20)
    end = read(q, "gpu")
    assert end["state"] == "cancelled" and len(end["pauses"]) == 1
    assert end["contended"] and "request_served" in end["contention_reasons"]


def test_a_job_ended_for_memory_is_queued_again(q, server):
    t = run(q, job(q, "big", SLEEP, mem_gb=50))
    until(lambda: up(q, "big"))
    with server.presence.enter(), server.presence.hold():
        t.join(20)
    assert not t.is_alive()
    ended = read(q, "big")
    assert ended["state"] == "cancelled" and "memory" in ended["cancel_reason"]
    again = read(q, ended["requeued_as"])
    assert again["state"] == "pending" and again["cmd"] == SLEEP
    assert "lease_id" not in again
    assert not psutil.pid_exists(ended["pid"])


def test_a_stopped_job_is_not_left_behind_by_a_dead_server(q, server, monkeypatch):
    monkeypatch.setattr(q.gpuq_lease, "ORPHAN_S", 0.2)
    t = run(q, job(q, "orphan", SLEEP))
    until(lambda: up(q, "orphan"))
    pid = read(q, "orphan")["pid"]
    with server.presence.enter():
        until(lambda: read(q, "orphan").get("paused"))
        monkeypatch.setattr(server.jobs, "close", lambda: None)  # it is killed
        monkeypatch.setattr(q.gpuq_lease.Ledger, "_call", _dead)
        until(lambda: not stopped(pid))
    until(lambda: not read(q, "orphan")["paused"])
    assert t.is_alive()
    q._patch_job(q.paths.jobs / "orphan.json", cancel=True)
    t.join(20)
    assert read(q, "orphan")["state"] == "cancelled"


def _dead(self, *a, **k):
    raise sys.modules["gpuq_lease"].ServerGoneError("refused")


def test_a_job_of_the_queue_that_goes_first_holds_the_other_through_the_server(
    q, server
):
    t = run(q, job(q, "low", SLEEP, priority=-1))
    until(lambda: up(q, "low"))
    pid = read(q, "low")["pid"]
    seen = q.paths.root / "seen"
    code = f"import subprocess; open({str(seen)!r}, 'w').write(subprocess.run(['/bin/ps','-o','state=','-p','{pid}'],capture_output=True,text=True).stdout)"
    job(q, "high", [sys.executable, "-c", code], timeout_s=60)
    until(lambda: read(q, "high")["state"] == "done")
    assert seen.read_text().startswith("T")  # one job at a time on the GPU
    until(lambda: not stopped(pid))  # and the server lets it go on
    until(lambda: not read(q, "low")["paused"])
    q._patch_job(q.paths.jobs / "low.json", cancel=True)
    t.join(20)


def test_a_new_daemon_starts_a_job_anew_that_was_still_waiting_for_its_grant(q, server):
    import subprocess

    p = subprocess.Popen(
        ["/bin/sh", "-c", q.gpuq_lease.STOP_FIRST + "echo ran"],
        start_new_session=True,
        stdout=subprocess.PIPE,
    )
    until(lambda: stopped(p.pid))
    j = job(
        q, "half", SHORT, state="running", granting=True, lease_id="lease_x",
        pid=p.pid, pid_start=q.proc_start(p.pid),
    )  # fmt: skip
    q._adopt(j, q.paths.jobs / "half.json", q.gate)
    p.wait(5)
    assert p.stdout.read() == b""
    assert read(q, "half")["state"] == "pending"


def test_without_the_switch_no_lease_is_asked_for(q, server):
    q.gate.configure({"urls": [server.url], "poll_s": 0.05, "idle_start_s": 0})
    run(q, job(q, "old", SHORT)).join(20)
    assert read(q, "old")["state"] == "done" and server.jobs.leases() == []
    assert json.loads((q.paths.jobs / "old.json").read_text()).get("lease_id") is None
