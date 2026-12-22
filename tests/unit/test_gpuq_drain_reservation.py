"""A memory-blocked job that waited RESERVE_S drains its lane (no new admissions) for at most RESERVE_MAX_S, once per window (VERIFY2 b47)."""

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
    pol = module.gpuq_policy
    monkeypatch.setattr(pol, "_patch_job", lambda *a, **k: None)
    monkeypatch.setattr(pol, "RESERVE_S", 2 * H)
    monkeypatch.setattr(pol, "RESERVE_MAX_S", 3 * H)
    monkeypatch.setattr(pol, "RESERVE_WINDOW_S", 12 * H)
    real = pol._blocker
    monkeypatch.setattr(
        pol,
        "_blocker",
        lambda j, g, *a, **k: (
            "mem" if j["id"].startswith("big") else real(j, g, *a, **k)
        ),
    )
    module.clock = clock
    return module


def mk(i, prio, wait=10, **kw):
    base = {"id": i, "label": i, "state": "pending", "submitted": NOW - wait, "priority": prio, "timeout_s": 3600, "cwd": "/x/o",
            "env": {"GPUQ_OWNER": "line"}, "device": "m5"}  # fmt: skip
    return {**base, **kw}


def admit(q, jobs):
    return q._admit(jobs, q.ServingGate())


def test_no_reservation_before_the_wait_bound(q):
    jobs = [mk("big", 1, wait=1 * H, mem_gb=100), mk("small", 1, wait=30)]
    assert admit(q, jobs)["id"] == "small"
    assert jobs[0].get("reserve_started") is None


@pytest.mark.parametrize("prio", [-1, 0, 1, 3])
def test_reservation_blocks_every_priority(q, prio):
    jobs = [mk("big", 1, wait=3 * H, mem_gb=100), mk("small", prio, wait=30)]
    assert admit(q, jobs) is None
    assert jobs[0]["reserve_started"] == NOW and jobs[1]["waiting"] == "drain"


def test_a_starved_backlog_job_and_a_gate_job_are_drained_too(q):
    jobs = [
        mk("big", 1, wait=3 * H, mem_gb=100),
        mk("bk", -1, wait=9 * H),
        mk("g", 2, wait=30, gate=True),
    ]
    assert admit(q, jobs) is None


def test_the_reserved_job_starts_when_it_fits(q):
    jobs = [mk("big", 1, wait=3 * H, mem_gb=100), mk("small", 3, wait=30)]
    assert admit(q, jobs) is None
    q.gpuq_policy._blocker = lambda j, g, *a, **k: None  # memory freed
    # the reservation hands it the lane ahead of the p3 job
    assert admit(q, jobs)["id"] == "big"


def test_an_outranked_whole_machine_job_gets_the_lane_not_only_a_mem_blocked_one(q):
    """BIGMOE waited as 'slot', not 'mem': admissible but never picked."""
    q.gpuq_policy._blocker = lambda j, g, *a, **k: None
    jobs = [mk("bigx", 1, wait=3 * H, mem_gb=110), mk("small", 3, wait=30)]
    assert admit(q, jobs)["id"] == "bigx" and jobs[0]["reserve_started"] == NOW
    small_only = [mk("mid", 1, wait=3 * H, mem_gb=20), mk("small", 3, wait=30)]
    # a job under RESERVE_MIN_GB never reserves (plain aging order)
    assert (
        admit(q, small_only)["id"] == "mid"
        and small_only[0].get("reserve_started") is None
    )


def test_the_reservation_expires_and_is_not_renewed_in_the_window(q):
    jobs = [mk("big", 1, wait=3 * H, mem_gb=100), mk("small", 1, wait=30)]
    assert admit(q, jobs) is None
    q.clock[0] = NOW + 3 * H + 1
    assert admit(q, jobs)["id"] == "small"  # expired: smaller work flows again
    assert jobs[0]["reserve_ended"] > 0
    q.clock[0] = NOW + 8 * H
    # still inside the 12 h window: no second reservation
    assert admit(q, jobs)["id"] == "small"
    q.clock[0] = NOW + 12 * H + 1
    # a new window: the job (still waiting) may reserve again
    assert admit(q, jobs) is None


def test_restart_keeps_an_active_reservation(q):
    jobs = [
        mk("big", 1, wait=3 * H, mem_gb=100, reserve_started=NOW - H),
        mk("small", 3, wait=30),
    ]
    assert admit(q, jobs) is None
    jobs[0]["reserve_started"] = NOW - 4 * H  # expired by the stamp on the job
    assert admit(q, jobs)["id"] == "small"


def test_other_lane_is_not_drained(q):
    jobs = [mk("big", 1, wait=3 * H, mem_gb=100), mk("small", 1, wait=30, device="m3")]
    assert admit(q, jobs)["id"] == "small"


def test_preemption_is_not_affected(q):
    jobs = [mk("big", 1, wait=3 * H, mem_gb=100), mk("small", 3, wait=30)]
    q._admit(jobs, q.ServingGate(), preempt=True)
    assert jobs[0].get("reserve_started") is None


def test_the_oldest_blocked_job_gets_the_one_reservation(q):
    jobs = [
        mk("big1", 1, wait=5 * H, mem_gb=100),
        mk("big2", 3, wait=3 * H, mem_gb=100),
        mk("small", 3, wait=30),
    ]
    assert admit(q, jobs) is None
    assert (
        jobs[0].get("reserve_started") == NOW and jobs[1].get("reserve_started") is None
    )


def test_a_window_job_is_not_drained_by_another_jobs_reservation(q):
    jobs = [mk("big", -3, wait=3 * H, mem_gb=100), mk("win", 9, wait=30)]
    assert admit(q, jobs)["id"] == "win"


def _fits(j):
    """The window has unloaded production: everything fits (this file's fixture blocks only ids that start with "big")."""
    return {**j, "id": "old-" + j["id"], "label": "old"}


@pytest.mark.parametrize("stamped", [False, True])
def test_a_reserved_job_that_fits_does_not_take_the_window(q, stamped):
    """Production is unloaded for the window, so a 70 GB p-3 job that waited 2 h fits at once: the window's job still goes first."""
    old = _fits(mk("a", -3, wait=3 * H, mem_gb=70))
    if stamped:
        old["reserve_started"] = NOW - 600
    jobs = [old, mk("win", 9, wait=30, mem_gb=40)]
    assert admit(q, jobs)["id"] == "win"
    if not stamped:
        assert old.get("reserve_started") is None  # its one turn per 12 h is not used up
    jobs[1]["state"] = "done"
    assert admit(q, jobs)["id"] == old["id"]  # after the window it has its turn


def test_no_reservation_while_the_windows_job_waits_for_memory(q):
    old = _fits(mk("a", 1, wait=3 * H, mem_gb=70))
    jobs = [old, mk("big-win", 9, wait=30, mem_gb=100)]
    admit(q, jobs)
    assert old.get("reserve_started") is None


@pytest.mark.parametrize("prio", [-3, 0, 3])
def test_a_long_waiting_job_gets_no_aged_admission_in_a_window(q, prio):
    old = _fits(mk("a", prio, wait=9 * H, mem_gb=10))
    assert admit(q, [old, mk("win", 9, wait=30)])["id"] == "win"
    assert q.gpuq_policy.starved_job([old, mk("x", 5)], [old, mk("x", 5)], NOW) is old


def test_a_window_timing_job_is_deferred_only_behind_the_windows_other_jobs(q):
    pol = q.gpuq_policy
    win = mk("win", 9, quiet=True, quiet_timeout=True)
    low, peer = mk("low", 1), mk("peer", 9)
    free = {"win": None, "low": None, "peer": None}
    assert pol._defer_for_quiet(dict(win), [win, low], free, NOW) is None
    assert pol._defer_for_quiet(dict(win), [win, low, peer], free, NOW) is peer
    ordinary = {**win, "priority": 2}
    assert pol._defer_for_quiet(ordinary, [ordinary, low], free, NOW) is low
