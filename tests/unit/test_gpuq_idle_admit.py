"""A p<0 backlog job is admitted once the M5 has been idle for IDLE_ADMIT_S, even while lines keep submitting p>=0 work (the active-lines hold)."""

import importlib
import sys
from pathlib import Path

import pytest

DEV = Path(__file__).resolve().parents[2] / "scripts" / "dev"
NOW = 1_000_000.0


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
    monkeypatch.setattr(module.gpuq_policy, "IDLE_ADMIT_S", 600.0)
    module.tick = clock
    return module


def mk(i, prio, **kw):
    return {
        "id": i,
        "label": i,
        "state": "pending",
        "submitted": NOW - 10,
        "priority": prio,
        "timeout_s": 3600,
        "cwd": "/x/owner",
        "env": {"GPUQ_OWNER": "line"},
        "device": "m5",
        **kw,
    }


def done(ago):
    return mk("done", -1, state="done", started=NOW - ago - 60, ended=NOW - ago)


def test_idle_seconds_zero_while_a_job_runs_else_time_since_the_last_end(q):
    assert (
        q.gpuq_policy.m5_idle_s(
            [done(100), mk("r", 0, state="running", started=NOW - 5)], NOW
        )
        == 0.0
    )
    assert q.gpuq_policy.m5_idle_s([done(100)], NOW) == 100
    assert q.gpuq_policy.m5_idle_s([], NOW) == float("inf")


def test_backlog_is_held_by_active_lines_until_the_gpu_has_been_idle_long_enough(q):
    active = mk(
        "line", 2, submitted=NOW - 30
    )  # a p2 job submitted lately keeps the lines "active"
    bk = mk("bk", -1)
    assert (
        q.gpuq_policy._backlog_grace_hold([done(300), active, bk], bk, NOW) is True
    )  # idle 300 s < 600 s
    assert (
        q.gpuq_policy._backlog_grace_hold([done(700), active, bk], bk, NOW) is False
    )  # idle 700 s: admitted
    assert q.gpuq_policy.idle_admit([done(700), active, bk], bk, NOW) is True
    assert (
        q.gpuq_policy.idle_admit([done(700), active, active], active, NOW) is False
    )  # p>=0 never uses the bypass


class _BusyCpu:
    """A CPU sampler that reports foreign load: the quiet window is not satisfied."""

    def sample(self, now):
        return {"foreign_cpu_pct": 900.0, "foreign_models": []}

    def blocked(self, job, sample, now):
        job.setdefault("quiet_wait_started", now)
        job.setdefault("quiet_since", now)
        return True


def test_an_idle_lane_does_not_admit_a_quiet_job_past_its_quiet_window(q, monkeypatch):
    """A --quiet job is a timing job: the idle bypass skips the grace and the active-lines hold, but the quiet window (and its recorded reason)
    still applies, else the job ran beside foreign CPU load with nothing on record."""
    quiet = mk("qt", -1, quiet=True)
    plain = mk("pl", -1)
    monkeypatch.setattr(q, "_jobs", lambda: [done(700), quiet, plain])
    monkeypatch.setattr(q.gpuq_policy, "_jobs", lambda: [done(700), quiet, plain])
    gate = type("G", (), {"cpu": _BusyCpu(), "enabled": False, "cfg": {}})()
    # grace / active lines: bypassed
    assert q.gpuq_policy.idle_admit([done(700), quiet], quiet, NOW) is True
    assert q.gpuq_policy._cpu_blocker(quiet, gate) == "cpu"
    # and the hold is on record
    assert quiet["quiet_hold_reason"] and "satisfied" not in quiet["quiet_hold_reason"]
    # a correctness job never waits for a quiet CPU
    assert q.gpuq_policy._cpu_blocker(plain, gate) is None


def test_two_backlog_jobs_are_never_admitted_in_one_tick(q):
    """One winner per lane per tick (the daemon starts it before the next lane / tick), and once it runs the lane is not idle: the second p<0 job gets no idle bypass."""
    gate = type("G", (), {"enabled": False, "cfg": {}, "cpu": None})()
    a, b = mk("a", -1), mk("b", -1, submitted=NOW - 5)
    winner = q.gpuq_policy._admit([done(700), a, b], gate)
    assert winner is not None and winner["id"] in ("a", "b")
    running = dict(winner, state="running", started=NOW)
    other = b if winner is a else a
    assert q.gpuq_policy.idle_admit([done(700), running, other], other, NOW) is False
