"""A p<0 backlog job waits BACKLOG_GRACE_S after the M5 lane was released; p>=0 does not."""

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
    monkeypatch.setattr(module.gpuq_policy, "BACKLOG_GRACE_S", 90.0, raising=False)
    module.clock = clock
    return module


def mk(i, prio, **kw):
    base = {
        "id": i,
        "label": i,
        "state": "pending",
        "submitted": NOW - 10,
        "priority": prio,
        "timeout_s": 3600,
        "cwd": "/x/owner",
        "env": {"GPUQ_OWNER": "line"},
        "device": "m5",
    }
    return {**base, **kw}


def released(ago):
    return mk("done", -1, state="done", started=NOW - ago - 60, ended=NOW - ago)


def test_backlog_waits_during_grace(q):
    jobs = [released(5), mk("bk", -1)]
    assert q._admit(jobs, q.ServingGate()) is None


def test_backlog_starts_after_grace(q):
    jobs = [released(5), mk("bk", -1)]
    q.clock[0] = NOW + 100
    assert q._admit(jobs, q.ServingGate())["id"] == "bk"


def test_backlog_starts_on_fresh_idle_queue(q):
    assert q._admit([mk("bk", -1)], q.ServingGate())["id"] == "bk"


def test_p0_and_above_unaffected(q):
    for prio in (0, 3):
        jobs = [released(5), mk("hi", prio), mk("bk", -1)]
        assert q._admit(jobs, q.ServingGate())["id"] == "hi"


def test_short_backlog_job_is_exempt(q):
    jobs = [released(5), mk("bk-tiny", -1)]
    assert q._admit(jobs, q.ServingGate())["id"] == "bk-tiny"


def line_job(ago):
    return mk(
        "line",
        0,
        state="done",
        submitted=NOW - ago,
        started=NOW - ago,
        ended=NOW - ago + 1,
    )


def test_long_backlog_waits_while_lines_are_active(q):
    jobs = [line_job(600), mk("bk", -1)]
    assert q._admit(jobs, q.ServingGate()) is None


def test_long_backlog_starts_once_lines_are_quiet(q):
    jobs = [line_job(q.gpuq_policy.BACKLOG_ACTIVE_S + 60), mk("bk", -1)]
    assert q._admit(jobs, q.ServingGate())["id"] == "bk"
