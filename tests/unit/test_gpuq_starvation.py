"""A p<0 job that waited STARVE_S gets one bounded admission per lane per window; never preempts (VERIFY2 b44)."""

import importlib
import sys
from pathlib import Path

import pytest

DEV = Path(__file__).resolve().parents[2] / "scripts" / "dev"
NOW = 1_000_000.0
H = 3600.0


@pytest.fixture
def q(tmp_path, monkeypatch):
    monkeypatch.setenv("GPUQ_DIR", str(tmp_path))
    sys.path.insert(0, str(DEV))
    import gpuq as module

    module = importlib.reload(module)
    clock = [NOW]
    monkeypatch.setattr(module.clock, "now", lambda: clock[0])
    monkeypatch.setattr(module.time, "time", lambda: clock[0])
    monkeypatch.setattr(module.gpuq_policy, "_patch_job", lambda *a, **k: None)
    monkeypatch.setattr(module.gpuq_policy, "STARVE_S", 4 * H)
    monkeypatch.setattr(module.gpuq_policy, "STARVE_WINDOW_S", 6 * H)
    monkeypatch.setattr(module.gpuq_policy, "STARVE_PRIORITY", 2)
    module.clock = clock
    return module


def mk(i, prio, wait=10, owner="line", **kw):
    base = {
        "id": i,
        "label": i,
        "state": "pending",
        "submitted": NOW - wait,
        "priority": prio,
        "timeout_s": 3600,
        "cwd": "/x/owner",
        "env": {"GPUQ_OWNER": owner},
        "device": "m5",
    }
    return {**base, **kw}


def stream(n=3, prio=1):
    return [mk(f"s{i}", prio, wait=30, owner="busy") for i in range(n)]


def test_young_backlog_loses_to_p1_stream(q):
    jobs = [*stream(), mk("bk", -1, wait=3 * H)]
    assert q._admit(jobs, q.ServingGate())["id"].startswith("s")


def test_starved_backlog_beats_p0_and_p1_stream(q):
    jobs = [*stream(), mk("p0", 0, wait=30), mk("bk", -1, wait=5 * H)]
    assert q._admit(jobs, q.ServingGate())["id"] == "bk"
    assert jobs[-1].get("starved_admit")


def test_bounded_priority_p3_still_wins(q):
    jobs = [mk("hi", 3, wait=30), mk("bk", -1, wait=5 * H)]
    assert q._admit(jobs, q.ServingGate())["id"] == "hi"


def test_gate_job_still_first(q):
    jobs = [mk("g", 2, wait=30, gate=True), mk("bk", -1, wait=5 * H)]
    assert q._admit(jobs, q.ServingGate())["id"] == "g"


def test_one_per_window_counts_from_end_and_survives_restart(q):
    prev = mk("prev", -1, state="done", started=NOW - 2 * H, ended=NOW - H, starved_admit=True)
    jobs = [prev, *stream(), mk("bk", -1, wait=9 * H)]
    assert q._admit(jobs, q.ServingGate())["id"].startswith("s")
    q.clock[0] = NOW + 5.5 * H  # window (6 h) after prev ended
    jobs = [prev, *stream(), mk("bk", -1, wait=9 * H)]
    assert q._admit(jobs, q.ServingGate())["id"] == "bk"


def test_no_second_while_one_running(q):
    run = mk("run", -1, state="running", started=NOW - 10, starved_admit=True)
    jobs = [run, *stream(), mk("bk2", -1, wait=9 * H)]
    assert q._admit(jobs, q.ServingGate())["id"].startswith("s")


def test_other_lane_is_independent(q):
    prev = mk("prev", -1, state="done", started=NOW - H, ended=NOW - 60, starved_admit=True, device="m3")
    jobs = [prev, *stream(), mk("bk", -1, wait=9 * H)]
    assert q._admit(jobs, q.ServingGate())["id"] == "bk"


def test_oldest_starved_first(q):
    jobs = [mk("b1", -1, wait=5 * H), mk("b2", -1, wait=9 * H)]
    assert q._admit(jobs, q.ServingGate())["id"] == "b2"


def test_starved_never_preempts(q):
    jobs = [mk("bk", -1, wait=9 * H)]
    assert q._admit(jobs, q.ServingGate(), preempt=True) is None
    assert q.gpuq_policy.starved_job(jobs, jobs, NOW) is jobs[0]
    assert q._preempting(jobs) == []


def test_starved_bypasses_line_hold(q):
    running = mk("held", 1, owner="busy", state="done", started=NOW - 600, ended=NOW - 5)
    jobs = [running, mk("s", 1, wait=30, owner="busy"), mk("bk", -1, wait=9 * H, owner="other")]
    assert q._admit(jobs, q.ServingGate())["id"] == "bk"


def test_no_backlog_no_change(q):
    jobs = stream()
    assert q._admit(jobs, q.ServingGate())["id"].startswith("s")
