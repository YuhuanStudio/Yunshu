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
