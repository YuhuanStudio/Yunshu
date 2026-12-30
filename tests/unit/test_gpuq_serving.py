"""gpuq serving awareness: idle-gated start, SIGSTOP preemption, pause records, memory admission."""

import contextlib
import http.server
import importlib.util
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


class FakeProd:
    """A tiny stand-in for /v1/yunshu/status whose load a test toggles."""

    def __init__(self):
        self.active = 0
        self.queued = 0
        outer = self

        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                body = json.dumps(
                    {"requests": {"active": outer.active, "queued": outer.queued}}
                ).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass

        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self):
        self.srv.shutdown()


@pytest.fixture
def prod():
    p = FakeProd()
    yield p
    p.close()


@pytest.fixture
def q(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "gpuq_serving_test", REPO / "scripts/dev/gpuq.py"
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    monkeypatch.setattr(m.paths, "root", tmp_path)
    monkeypatch.setattr(m.paths, "jobs", tmp_path / "jobs")
    monkeypatch.setattr(m.paths, "logs", tmp_path / "logs")
    monkeypatch.setattr(m, "POLL_S", 0.05)
    (tmp_path / "jobs").mkdir()
    (tmp_path / "logs").mkdir()
    for k in list(os.environ):
        if k.startswith("GPUQ_") and k not in ("GPUQ_DIR", "GPUQ_MACHINE_LOCK"):
            monkeypatch.delenv(k)
    # Jobs get SIGINT on timeout / cancel. A suite started from a background shell
    # job runs with SIGINT ignored, which the jobs would inherit (each such test
    # then waited 30 s for the SIGKILL fallback); the daemon resets it the same way.
    restore = signal.getsignal(signal.SIGINT)
    if restore is signal.SIG_IGN:
        signal.signal(signal.SIGINT, signal.SIG_DFL)
    yield m
    if restore is signal.SIG_IGN:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    # A failed assertion can leave a job stopped (SIGSTOP) with no runner left to
    # resume or cancel it; reap every job process group the test started.
    for f in (tmp_path / "jobs").glob("*.json"):
        pid = m._read(f).get("pid")
        if pid:
            for sig in (signal.SIGCONT, signal.SIGKILL):
                with contextlib.suppress(OSError):
                    os.killpg(pid, sig)


@pytest.fixture
def gp():
    sys.path.insert(0, str(REPO / "scripts/dev"))
    import gpuq_pause

    return gpuq_pause


def _gate(q, prod, **kw):
    g = q.ServingGate()
    cfg = {
        "urls": [prod.url],
        "poll_s": 0.05,
        "idle_start_s": 0.3,
        "idle_resume_s": 0.3,
    }
    g.configure({**cfg, **kw})
    return g


def _job(q, cmd, **kw):
    jid = f"j{len(list(q.paths.jobs.glob('*.json')))}"
    job = {
        "id": jid,
        "label": "t",
        "cmd": cmd,
        "cwd": os.getcwd(),
        "env": dict(os.environ),
        "timeout_s": 60,
        "stall_s": 60,
        "priority": 0,
        "submitted": time.time(),
        "state": "pending",
        "mem_gb": 0,
        **kw,
    }
    path = q.paths.jobs / f"{jid}.json"
    q._write(path, job)
    return job, path


def _state(pid):
    return subprocess.run(
        ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True
    ).stdout.strip()


def _run_bg(q, job, path, gate):
    t = threading.Thread(target=q._run_one, args=(job, path, gate), daemon=True)
    t.start()
    return t


def _wait_for(cond, timeout=10.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


def test_default_without_servers_is_unchanged(q):
    g = q.ServingGate()
    g.configure(q.load_serving_config())
    assert not g.enabled and g.may_start() and not g.busy
    job, path = _job(
        q, ["true"], mem_gb=10_000
    )  # absurd need: ignored without a serving config
    assert q.gpuq_policy._blocker(job, g) is None
    q._run_one(job, path, g)
    done = q._read(path)
    assert done["state"] == "done" and done["pauses"] == []


def test_config_file_and_env(q, monkeypatch):
    (q.paths.root / "serving.json").write_text(
        json.dumps({"urls": ["http://a"], "idle_start_s": 5})
    )
    assert q.load_serving_config()["urls"] == ["http://a"]
    monkeypatch.setenv("GPUQ_SERVING_URLS", "http://b, http://c")
    monkeypatch.setenv("GPUQ_IDLE_RESUME_S", "7")
    cfg = q.load_serving_config()
    assert cfg["urls"] == ["http://b", "http://c"]
    assert cfg["idle_resume_s"] == 7 and cfg["idle_start_s"] == 5


def test_idle_gated_start(q, prod, monkeypatch):
    now = [1000.0]  # injected clock: the idle window is stepped, not slept through
    monkeypatch.setattr(q.clock, "now", lambda: now[0])
    g = _gate(q, prod)
    job, _ = _job(q, ["true"])
    prod.active = 1
    g.poll()
    assert q.gpuq_policy._blocker(job, g) == "idle"
    prod.active = 0
    g.poll()
    assert (
        q.gpuq_policy._blocker(job, g) == "idle"
    )  # idle, but not for idle_start_s yet
    now[0] += 0.35
    g.poll()
    assert q.gpuq_policy._blocker(job, g) is None
    prod.queued = 1  # queued alone also counts as busy
    g.poll()
    assert g.busy and q.gpuq_policy._blocker(job, g) == "idle"


def test_every_server_must_be_idle(q, prod):
    other = FakeProd()
    try:
        g = _gate(q, prod, urls=[prod.url, other.url], idle_start_s=0)
        other.active = 1
        g.poll()
        assert g.busy
        other.active = 0
        g.poll()
        assert not g.busy and g.may_start()
    finally:
        other.close()


def test_serving_ok_bypasses_gate(q, prod):
    g = _gate(q, prod)
    prod.active = 3
    g.poll()
    job, _ = _job(q, ["true"], serving_ok=True)
    assert q.gpuq_policy._blocker(job, g) is None
    other, _ = _job(q, ["true"])
    picked = q._pick([job, other], lambda j: q.gpuq_policy._blocker(j, g) is None)
    assert picked["id"] == job["id"]


def test_unreachable_is_idle_but_errors_are_busy(q):
    assert (
        sys.modules["gpuq_serving"]._fetch_busy("http://127.0.0.1:9", None, timeout=1)
        is False
    )  # refused

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(500)
            self.end_headers()

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        assert (
            sys.modules["gpuq_serving"]._fetch_busy(
                f"http://127.0.0.1:{srv.server_address[1]}", None
            )
            is True
        )
    finally:
        srv.shutdown()


def test_serving_probes_mark_internal(q, monkeypatch):
    import io
    import urllib.request

    seen = []

    def urlopen(request, timeout):
        seen.append((request.full_url, request.get_header("X-yunshu-internal")))
        return io.BytesIO(b'{"requests": {}, "paused": false}')

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    serving = sys.modules["gpuq_serving"]
    assert serving._fetch_busy("http://127.0.0.1:1234", None) is False
    assert serving._fetch_off("http://127.0.0.1:1234", None) is False
    assert seen == [
        ("http://127.0.0.1:1234/v1/yunshu/status", "1"),
        ("http://127.0.0.1:1234/v1/yunshu/maintenance", "1"),
    ]


def test_preempt_pause_resume_and_intervals(q, prod):
    g = _gate(q, prod)
    job, path = _job(q, ["sleep", "30"], timeout_s=30)
    g.poll()
    polls = []
    real_poll = g.poll
    g.poll = lambda *a, **k: polls.append(1) or real_poll(*a, **k)
    t = _run_bg(q, job, path, g)
    assert _wait_for(lambda: job.get("pid"))
    pid = job["pid"]
    assert _wait_for(lambda: _state(pid)[:1] in "SR")
    t_busy = time.time()
    polls_before = len(polls)
    prod.active = 1
    assert _wait_for(lambda: _state(pid).startswith("T"), 30.0)
    # counted in polls, not seconds: the pause follows the first poll that sees the busy server
    # (one poll may already be in flight), however slow the host is
    assert len(polls) - polls_before <= 3
    assert q._read(path)["paused"] is True
    pf = json.loads((q.paths.logs / f"{job['id']}.pauses.json").read_text())
    assert len(pf["pauses"]) == 1 and pf["pauses"][0][1] is None
    prod.active = 0
    assert _state(pid).startswith("T")  # still inside the idle-resume window
    assert _wait_for(lambda: _state(pid)[:1] in "SR", 30.0)
    # The process resumes (SIGCONT) just before the record is written.
    assert _wait_for(lambda: q._read(path)["paused"] is False, 30.0)
    d = q._read(path)
    assert len(d["pauses"]) == 1
    t0, t1 = d["pauses"][0]
    assert t0 >= t_busy - 0.1 and t1 - t0 >= 0.25
    q._patch_job(path, cancel=True)
    t.join(60)  # generous: the full suite runs beside GPU jobs
    assert q._read(path)["state"] == "cancelled"


def test_paused_time_excluded_from_timeout_and_stall(q, prod):
    g = _gate(q, prod, idle_resume_s=0.1)
    # 2.0 s of work, 3 s timeout and stall limits, stopped for well over 3 s in the middle.
    # (1.5 s limits left 0.3 s of slack: ci-local on a host at 900% CPU timed the job out, 2026-11-10.)
    # The work window is what the runner has to notice the busy server within: at 1.2 s a
    # starved runner thread under -n 8 load let the job finish before the pause (the same
    # race the priority-preemption test had on 12-16); at 2.0 s the tolerance is ~2 s, and
    # the exclusion value is unchanged — the 3.6 s stop still exceeds the 3.0 s timeout, so
    # wall-clock accounting would kill the job, while its active time stays under.
    job, path = _job(
        q,
        ["sh", "-c", "echo a; sleep 1.2; echo b; sleep 0.8; echo c"],
        timeout_s=3.0,
        stall_s=3.0,
    )
    g.poll()
    t = _run_bg(q, job, path, g)
    assert _wait_for(lambda: job.get("pid"))
    time.sleep(0.2)
    prod.active = 1
    assert _wait_for(lambda: q._read(path).get("paused"), 2)
    time.sleep(3.6)
    prod.active = 0
    t.join(60)  # generous: the full suite runs beside GPU jobs
    d = q._read(path)
    assert d["state"] == "done", d
    assert sum(b - a for a, b in d["pauses"]) > 3.0


def test_timeout_still_fires_on_active_time(q, prod):
    g = _gate(q, prod)
    job, path = _job(q, ["sleep", "30"], timeout_s=0.5, stall_s=60)
    g.poll()
    t = _run_bg(q, job, path, g)
    t.join(60)  # generous: the full suite runs beside GPU jobs
    assert q._read(path)["state"] == "timeout"


def test_serving_ok_job_is_never_paused(q, prod):
    g = _gate(q, prod)
    prod.active = 1
    g.poll()
    job, path = _job(q, ["sh", "-c", "sleep 0.5"], serving_ok=True)
    q._run_one(job, path, g)
    d = q._read(path)
    assert d["state"] == "done" and d["pauses"] == []


def test_job_id_env_is_exported_to_the_job(q, prod):
    """Jobs see their own id as GPUQ_JOB_ID (fullcmp cells attribute records to it)."""
    g = _gate(q, prod)
    out = q.paths.root / "jid.txt"
    job, path = _job(
        q,
        ["sh", "-c", 'echo "$GPUQ_JOB_ID" > "$OUTF"'],
        env={**os.environ, "OUTF": str(out), "GPUQ_JOB_ID": "submitter-spoof"},
    )
    q._run_one(job, path, g)
    assert out.read_text().strip() == job["id"]


def test_pause_file_env_and_helper(q, prod, gp, monkeypatch):
    g = _gate(q, prod)
    out = q.paths.root / "o.txt"
    job, path = _job(
        q,
        ["sh", "-c", 'echo "$GPUQ_PAUSE_FILE" > "$OUTF"'],
        env={**os.environ, "OUTF": str(out)},
    )
    q._run_one(job, path, g)
    assert out.read_text().strip() == str(q.paths.logs / f"{job['id']}.pauses.json")

    f = q.paths.root / "p.json"
    f.write_text(json.dumps({"pauses": [[100.0, 110.0], [200.0, None]]}))
    monkeypatch.setenv("GPUQ_PAUSE_FILE", str(f))
    assert gp.was_paused(105, 106) and gp.was_paused(95, 101)
    assert not gp.was_paused(111, 150)
    assert gp.was_paused(300, 301)  # an open interval runs to now
    f.write_text("garbage")
    assert gp.was_paused(0, 1)  # unreadable file fails closed
    monkeypatch.delenv("GPUQ_PAUSE_FILE")
    assert not gp.was_paused(0, 1e12)  # not under gpuq


def test_timed_retries_then_fails_closed(q, gp, monkeypatch):
    monkeypatch.setattr(gp, "_RETRY_WAIT_S", 0)
    f = q.paths.root / "p.json"
    monkeypatch.setenv("GPUQ_PAUSE_FILE", str(f))
    calls = []

    def sample():
        calls.append(1)
        now = time.time()
        pauses = [[now - 1, now + 1]] if len(calls) == 1 else []
        f.write_text(json.dumps({"pauses": pauses}))
        return "ok"

    f.write_text(json.dumps({"pauses": []}))
    assert gp.timed(sample) == "ok" and len(calls) == 2
    f.write_text(json.dumps({"pauses": [[0, 1e12]]}))
    with pytest.raises(gp.PausedSampleError):
        gp.timed(lambda: 1, retries=2)


def test_paused_seconds_merges_overlapping_pauses(gp, monkeypatch, tmp_path):
    # overlapping pauses are one stopped span: 10..20 and 15..30 cover 20 s, not 25 s
    assert gp.paused_seconds(0, 100, [(10, 20), (15, 30)]) == 20.0
    assert gp.paused_seconds(12, 18, [(10, 20)]) == 6.0
    # the gate's wrapper (scripts/release/gate_checks.py) must agree on the same file
    spec = importlib.util.spec_from_file_location(
        "gate_checks_pause_test", REPO / "scripts/release/gate_checks.py"
    )
    gc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gc)
    f = tmp_path / "p.json"
    f.write_text(json.dumps({"pauses": [[10, 20], [15, 30]]}))
    monkeypatch.setenv("GPUQ_PAUSE_FILE", str(f))
    assert gc.paused_seconds(0, 100) == 20.0
    f.write_text("garbage")  # unreadable file: the whole window counts as stopped
    assert gc.paused_seconds(0, 100) == 100.0


def test_gpuq_pause_and_serving_reader_parse_the_same_fixture(
    gp, monkeypatch, tmp_path
):
    # both callers must read one pause file identically: the serving reader is the only parser
    spec = importlib.util.spec_from_file_location(
        "serving_pauses_parity_test", REPO / "python/yunshu_engine/serving/pauses.py"
    )
    sp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sp)
    assert gp._pauses.__spec__.origin == str(sp.__spec__.origin)
    fixtures = {
        "doc.json": {
            "pauses": [[10, 20], [20, 25], [30, 31.5]]
        },  # touching counts as overlap
        "bare.json": [[10, 20], [15, 30]],  # bare list form is accepted
        "empty.json": {"pauses": []},
        "reversed.json": {"pauses": [[5, 1]]},  # malformed: fails closed
        "garbage.json": "not json",
    }
    probes = [(0, 5), (9, 10), (12, 18), (25, 26), (25.5, 29), (31, 40), (0, 100)]
    for name, doc in fixtures.items():
        f = tmp_path / name
        f.write_text(doc if isinstance(doc, str) else json.dumps(doc))
        monkeypatch.setenv("GPUQ_PAUSE_FILE", str(f))
        try:
            expected_spans = sp.read_pause_file(str(f), now=1e12)
        except sp.PauseDataError:
            expected_spans = None
        if expected_spans is None:
            assert gp.was_paused(0, 1) is True
            with pytest.raises(ValueError):
                gp.pause_intervals(str(f))
            continue
        assert gp.pause_intervals(str(f)) == expected_spans
        for t0, t1 in probes:
            assert gp.was_paused(t0, t1, str(f)) == sp.was_paused(
                t0, t1, str(f), now=1e12
            )
            assert gp.paused_seconds(t0, t1, expected_spans) == sp.paused_seconds(
                t0, t1, expected_spans
            )


def test_memory_admission(q, prod, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(q.clock, "now", lambda: now[0])
    g = _gate(q, prod, reserve_gb=16)
    job, _ = _job(q, ["true"], mem_gb=24)
    assert (
        q.gpuq_policy.mem_blocked(job, g, free=lambda: 50.0) is False
    )  # 50 - 24 >= 16
    assert q.gpuq_policy.mem_blocked(job, g, free=lambda: 39.0) is True  # 39 - 24 < 16
    assert (
        q.gpuq_policy.mem_blocked(job, g, free=lambda: None) is False
    )  # unmeasurable: no wedge
    small, _ = _job(q, ["true"], mem_gb=0)
    assert q.gpuq_policy.mem_blocked(small, g, free=lambda: 1.0) is False
    g.poll()
    now[0] += 0.35
    g.poll()
    assert q.gpuq_policy._blocker(job, g, free=lambda: 39.0) == "mem"
    assert q.gpuq_policy._blocker(job, g, free=lambda: 60.0) is None
    off = q.ServingGate()
    off.configure({})
    assert (
        q.gpuq_policy.mem_blocked(job, off, free=lambda: 1.0) is False
    )  # no config: unchanged
    explicit = q.ServingGate()
    explicit.configure({"reserve_gb": 8})
    assert q.gpuq_policy.mem_blocked(job, explicit, free=lambda: 20.0) is True


def test_free_memory_reads_something(q):
    v = q.gpuq_policy.free_memory_gb()
    assert v is None or v > 0


def test_status_labels(q):
    assert q.gpuq_views.display_state({"state": "running", "paused": True}) == "paused"
    assert (
        q.gpuq_views.display_state({"state": "pending", "waiting": "idle"})
        == "wait-idle"
    )
    assert (
        q.gpuq_views.display_state({"state": "pending", "waiting": "mem"}) == "wait-mem"
    )
    assert q.gpuq_views.display_state({"state": "running"}) == "running"


def test_pauser_only_signals_job_group(q, monkeypatch):
    monkeypatch.setattr(q.gpuq_process, "job_owned", lambda job: True)
    sent = []
    monkeypatch.setattr(q.os, "killpg", lambda pid, sig: sent.append((pid, sig)))
    job, path = _job(q, ["true"], pid=4242)
    p = q.Pauser(job, path)
    p.pause(1.0)
    p.resume(2.0)
    assert sent == [(4242, q.signal.SIGSTOP), (4242, q.signal.SIGCONT)]
    job["pid"] = 1  # never pid 0/1 (would be everything / launchd)
    sent.clear()
    p.pause(3.0)
    assert sent == []


def test_priority_preemption_runs_high_while_low_stopped(q, monkeypatch):
    # CPU stand-ins only: low work has tight active timeout/stall limits.
    monkeypatch.setattr(q.gpuq_policy, "free_memory_gb", lambda: 100.0)
    # High is pending BEFORE low's runner starts, and low's sleep is long against its
    # active limits: the preemption premise (low still mid-sleep when the priority work
    # is noticed) must not depend on the runner thread being scheduled within low's
    # sleep. Under -n 8 load the runner starved past low's 1.0 s sleep and high never
    # ran (12-16, line/deps-sync full run; the test passed alone twice). The geometry
    # keeps the active-accounting value: the ~4 s stop window exceeds low's 3.0 s
    # timeout, so wall-clock accounting would kill it, while its ~2.0 s of active sleep
    # stays under.
    high, hp = _job(
        q,
        [sys.executable, "-c", "import time; time.sleep(4.0)"],
        priority=0,
        mem_gb=24,
    )
    low, path = _job(
        q,
        [
            sys.executable,
            "-c",
            "import time; print('low', flush=True); time.sleep(2.0)",
        ],
        priority=-1,
        timeout_s=3.0,
        stall_s=3.0,
        mem_gb=24,
    )
    t = _run_bg(q, low, path, q.ServingGate())
    assert _wait_for(lambda: low.get("pid"))
    try:
        assert _wait_for(lambda: q._read(hp).get("state") == "running", 10)
        # pause() records the flag and the open interval before it signals and before
        # the nested high run starts: both are deterministic once high is running.
        assert q._read(path)["paused"] is True
        assert (
            json.loads((q.paths.logs / (low["id"] + ".pauses.json")).read_text())[
                "pauses"
            ][-1][1]
            is None
        )
        # SIGSTOP lands asynchronously: wait for the state instead of asserting it.
        assert _wait_for(lambda: _state(low["pid"]).startswith("T"), 5)
        t.join(15)
        assert not t.is_alive()
        done = q._read(path)
        hd = q._read(hp)
        assert done["state"] == hd["state"] == "done"
        assert done["pauses"][0][1] - done["pauses"][0][0] >= 3.0
        assert done["paused"] is False
        assert hd["ended"] <= done["pauses"][0][1]
    finally:
        q._patch_job(path, cancel=True)
        q._patch_job(hp, cancel=True)
        t.join(8)


@pytest.mark.parametrize("available", [20.0, None])
def test_priority_preemption_never_stops_when_memory_not_admitted(
    q, monkeypatch, available
):
    monkeypatch.setattr(q.gpuq_policy, "free_memory_gb", lambda: available)
    low, path = _job(q, ["sleep", "0.5"], priority=-2, mem_gb=24)
    high, hp = _job(q, ["true"], priority=0, mem_gb=24)
    q._run_one(low, path)
    assert q._read(path)["state"] == "done"
    assert q._read(path)["pauses"] == []
    assert q._read(hp)["state"] == "pending"


def test_priority_pause_drains_all_high_jobs_before_resuming(q, monkeypatch):
    monkeypatch.setattr(q.gpuq_policy, "free_memory_gb", lambda: 100.0)
    # The low job must outlive monitor/ps work on a swapping CI host. End it
    # after both high jobs finish, instead of racing a 0.6 s wall-clock sleep.
    low, path = _job(q, ["sleep", "60"], priority=-1, mem_gb=24)
    _, first = _job(q, ["sleep", "0.1"], priority=0, mem_gb=24)
    _, second = _job(q, ["sleep", "0.1"], priority=1, mem_gb=24)
    thread = _run_bg(q, low, path, q.ServingGate())
    try:
        assert _wait_for(lambda: q._read(first).get("state") == "done", 60.0)
        assert _wait_for(lambda: q._read(path).get("paused") is False, 30.0)
    finally:
        q._patch_job(path, cancel=True)
        thread.join(60)
    done = q._read(path)
    assert done["state"] == "cancelled" and len(done["pauses"]) == 1
    assert q._read(second)["ended"] <= q._read(first)["started"]
    assert done["pauses"][0][1] >= q._read(first)["ended"]


def test_priority_pause_waits_for_pending_then_resumes_on_cancel(q, monkeypatch):
    monkeypatch.setattr(q.gpuq_process, "job_owned", lambda job: True)
    # Requeues exhausted: a stopped backlog job keeps its pause while p0 waits.
    low, path = _job(
        q, ["true"], priority=-1, pid=4242, state="running", requeues=q.MAX_REQUEUES
    )
    _, hp = _job(q, ["true"], priority=0, mem_gb=24)
    monkeypatch.setattr(q.os, "killpg", lambda *_: None)
    monkeypatch.setattr(q.gpuq_policy, "free_memory_gb", lambda: 1.0)
    p = q.Pauser(low, path)
    p.pause(time.time(), reason="priority")
    g = q.ServingGate()
    assert q._priority_step(p, g, time.time()) is True
    assert q._read(hp)["waiting"] == "mem"
    q._patch_job(hp, cancel=True)
    assert q._priority_step(p, g, time.time()) is False
    p.step(g, False, time.time())
    assert not p.paused


def test_preempting_runner_error_does_not_abandon_low_job(q, monkeypatch):
    low, path = _job(q, ["sleep", "0.3"], priority=-1, mem_gb=24)
    _, hp = _job(q, ["true"], priority=0, mem_gb=24)
    run = q._run_one

    def fail_high(job, path, gate=None):
        if job["priority"] >= 0:
            raise RuntimeError("injected runner error")
        return run(job, path, gate)

    monkeypatch.setattr(q, "_run_one", fail_high)
    monkeypatch.setattr(q.gpuq_policy, "free_memory_gb", lambda: 100.0)
    run(low, path)
    assert q._read(path)["state"] == "done"
    assert q._read(path)["paused"] is False
    assert q._read(hp)["state"] == "failed"


def test_adoption_closes_open_pause_file(q, monkeypatch):
    job, path = _job(
        q,
        ["true"],
        state="running",
        priority=-1,
        pid=123,
        pauses=[[time.time() - 3, None]],
        paused=True,
        pause_reason="priority",
    )
    monkeypatch.setattr(q, "job_alive", lambda _: False)
    q._adopt(job, path)
    saved = json.loads((q.paths.logs / (job["id"] + ".pauses.json")).read_text())
    assert saved["pauses"][0][1] is not None
    assert q._read(path)["state"] == "lost"


@pytest.mark.parametrize("already_paused", [False, True])
def test_priority_holds_pause_during_serving_start_window(
    q, monkeypatch, already_paused
):
    monkeypatch.setattr(q.gpuq_process, "job_owned", lambda job: True)
    monkeypatch.setattr(q.gpuq_policy, "free_memory_gb", lambda: 100.0)
    signals = []
    monkeypatch.setattr(q.os, "killpg", lambda pid, sig: signals.append((pid, sig)))
    low, path = _job(q, ["true"], state="running", pid=4242, priority=-1, mem_gb=24)
    _, hp = _job(q, ["true"], priority=0, mem_gb=24)
    p = q.Pauser(low, path)
    if already_paused:
        p.pause(time.time() - 2)
    g = q.ServingGate(fetch=lambda *_: False)
    g.configure(
        {"urls": ["http://production"], "idle_start_s": 120, "idle_resume_s": 0}
    )
    g.poll()
    assert g.may_resume() and not g.may_start()
    assert q._priority_step(p, g, time.time()) is True
    assert p.paused and low["pause_reason"] == "priority"
    assert q._read(hp)["state"] == "pending"
    assert q._read(hp)["waiting"] == "idle"
    assert signals == [(4242, q.signal.SIGSTOP)]


def test_interleaved_short_job_is_never_paused_for_priority(q, monkeypatch):
    # The short lane starts a short job in place of a waiting long p>=0 job; pausing it
    # for that job left the GPU idle (live queue 2026-10-08: paused after 3 s, nothing ran).
    monkeypatch.setattr(q.gpuq_policy, "free_memory_gb", lambda: 100.0)
    low, path = _job(
        q,
        [sys.executable, "-c", "import time; time.sleep(1.0)"],
        priority=-1,
        timeout_s=3.0,
        stall_s=3.0,
        mem_gb=24,
    )
    low["interleaved"] = True
    q._write(path, low)
    t = _run_bg(q, low, path, q.ServingGate())
    assert _wait_for(lambda: low.get("pid"))
    high, hp = _job(
        q, [sys.executable, "-c", "import time; time.sleep(0.2)"], priority=0, mem_gb=24
    )
    try:
        t.join(8)
        assert not t.is_alive()
        done = q._read(path)
        assert done["state"] == "done"
        assert not done.get("pauses")
        assert q._read(hp).get("state") == "pending"
    finally:
        q._patch_job(path, cancel=True)
        q._patch_job(hp, cancel=True)
        t.join(8)


def test_memory_blocked_head_holds_a_free_lane_briefly(q, prod, monkeypatch):
    """2026-11-11: a p3 60 GB probe waited 90 min while 14 GB p2 jobs took every release; the
    head now holds the free lane up to MEM_HOLD_MAX_S, then lets one smaller job run and holds again."""
    clock = [1000.0]
    monkeypatch.setattr(q.clock, "now", lambda: clock[0])
    g = _gate(q, prod, reserve_gb=16)
    g.poll()
    clock[0] += 0.35
    g.poll()
    big, _ = _job(q, ["true"], mem_gb=60, priority=3)
    small, _ = _job(q, ["true"], mem_gb=14, priority=2)
    # free 50 GB, reserve 16: the 60 GB head is memory-blocked, the 14 GB job is not
    monkeypatch.setattr(
        q.gpuq_policy,
        "_blocker",
        lambda job, gate, cpu=True: "mem" if job["mem_gb"] > 34 else None,
    )
    monkeypatch.setattr(q.gpuq_policy, "_cpu_blocker", lambda job, gate: None)
    jobs = [big, small]
    assert (
        q._admit(jobs, g) is None
    )  # hold: the small job does not jump the memory-blocked head
    clock[0] += q.gpuq_policy.MEM_HOLD_MAX_S + 1
    assert (
        q._admit(jobs, g)["id"] == small["id"]
    )  # bounded: memory never freed, one small job runs
    assert big.get("mem_hold_started") is None
    assert q._admit(jobs, g)["id"] == small["id"]  # another tick is not a release
    small.update(state="done", started=clock[0], ended=clock[0] + 1)
    clock[0] += 2
    assert q._admit(jobs, g) is None


def test_background_actors_do_not_count_as_serving(q):
    """12-18: the RSI worker agents kept production busy all day and p<0 jobs never started. Requests from the
    configured background actors do not hold the gate; the operator's own, unattributed rows and queued work do."""
    fg = sys.modules["gpuq_serving"]._foreground
    bg = frozenset({"key:rsi1", "key:rsi2"})
    worker = {
        "active": 2,
        "queued": 0,
        "items": [{"actor": "key:rsi1"}, {"actor": "key:rsi2"}],
    }
    assert fg(worker, bg) is False
    assert fg(worker, frozenset()) is True  # no list configured: every request counts
    assert (
        fg({**worker, "items": [{"actor": "key:rsi1"}, {"actor": "owner"}]}, bg) is True
    )
    assert (
        fg({**worker, "items": [{"actor": "key:rsi1"}, {}]}, bg) is True
    )  # unattributed row fails closed
    assert (
        fg({**worker, "items": [{"actor": "key:rsi1"}]}, bg) is True
    )  # fewer rows than active: fail closed
    assert fg({**worker, "queued": 1}, bg) is True  # queued work always counts
    assert fg({"active": 0, "queued": 0, "items": []}, bg) is False


def test_gate_passes_background_list_only_when_configured(q):
    seen = []

    def fake(url, key, **kw):
        seen.append(kw)
        return False

    g = sys.modules["gpuq_serving"].ServingGate(fetch=fake)
    g.configure({"urls": ["http://x"]})
    g.poll(now=0.0)
    g.configure({"urls": ["http://x"], "background_actors": ["key:rsi1"]})
    g.poll(now=1.0)
    assert seen == [{}, {"background": frozenset({"key:rsi1"})}]


def test_timing_jobs_keep_the_strict_clock(q):
    """Worker-agent traffic lets ordinary jobs start but never a timing job (--quiet / '-speed')."""
    srv = sys.modules["gpuq_serving"]
    g = srv.ServingGate(
        fetch=lambda url, key, **kw: (True, False)
    )  # only background requests active
    g.configure(
        {"urls": ["http://x"], "background_actors": ["key:rsi"], "idle_start_s": 10}
    )
    g.poll(now=0.0)
    g.poll(now=20.0)
    assert g.may_start(now=20.0, strict=False) is True
    assert g.may_start(now=20.0, strict=True) is False
    assert g.is_busy(strict=True) and not g.is_busy(strict=False)
    assert srv.timing_job({"quiet": True}) and srv.timing_job({"label": "x-speed"})
    assert not srv.timing_job({"label": "quality-ref0"})


def test_an_idle_servers_model_is_not_free_memory(monkeypatch):
    """Inactive pages are what programs hold but do not use just now; granted to a job, they are compressed."""
    sys.path.insert(0, str(REPO / "scripts" / "dev"))
    import gpuq_serving

    text = (
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
        "Pages free:                                   1000.\n"
        "Pages inactive:                            3000000.\n"
        "Pages speculative:                              50.\n"
        "Pages purgeable:                                10.\n"
        "File-backed pages:                             200.\n"
    )
    monkeypatch.setattr(
        gpuq_serving.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout=text),
    )
    assert gpuq_serving.free_memory_gb() == (1000 + 200 + 10) * 16384 / 1e9
