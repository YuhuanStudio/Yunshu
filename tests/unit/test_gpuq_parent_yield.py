"""12-21 01:04: a yunshu-verify quality parent (declared 45 GB, real footprint 6.4 GB) held the single m5 lane while its children and the
lead window's p9 jobs waited behind it. A parent that only waits yields the lane; its declared memory is a few GB."""

import importlib.util
import sys
import time
import types
from pathlib import Path

import pytest

DEV = Path(__file__).resolve().parents[2] / "scripts/dev"
QUALITY = [
    "env",
    "PYTHONPATH=python",
    sys.executable,
    "-m",
    "yunshu_verify",
    "quality",
    "model",
    "--mem-gb",
    "56",
]


@pytest.fixture
def q(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "gpuq_parent_yield_test", DEV / "gpuq.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.gpuq_overrun, "budget_gb", lambda r: 1e9)
    module.time = types.SimpleNamespace(**vars(time))
    for name, path in (
        ("ROOT", tmp_path),
        ("JOBS", tmp_path / "jobs"),
        ("LOGS", tmp_path / "logs"),
    ):
        monkeypatch.setattr(module.paths, name.lower(), path)
        path.mkdir(exist_ok=True)
    monkeypatch.setattr(module, "_ensure_daemon", lambda: None)
    monkeypatch.setattr(module.gpuq_process, "job_owned", lambda job: True)
    return module


def rec(jid, **kw):
    return {
        "id": jid,
        "label": jid,
        "state": "pending",
        "priority": 1,
        "submitted": 1.0,
        "cmd": ["true"],
        "env": {},
        "mem_gb": 4,
        **kw,
    }


def parent(**kw):
    return rec("P", state="running", cmd=QUALITY, mem_gb=45, started=1.0, pid=1, **kw)


def child(jid="c1", **kw):
    return rec(jid, env={"GPUQ_PARENT_JOB": "P"}, **kw)


def test_a_parent_waits_only_while_a_child_is_pending_or_running(q):
    assert q.waiting_parent(parent(), [parent(), child()])
    assert q.waiting_parent(parent(), [parent(), child(state="running")])
    assert not q.waiting_parent(parent(), [parent()])
    assert not q.waiting_parent(parent(), [parent(), child(state="done")])
    assert not q.waiting_parent(parent(), [parent(), child(cancel=True)])
    other = rec("X", state="running", cmd=["python", "bench.py"])
    assert not q.waiting_parent(other, [other, child()])


def test_children_of_a_waiting_parent_preempt_at_any_priority(q):
    jobs = [
        parent(),
        child("c1", priority=-3),
        rec("stranger", priority=-3),
        rec("window", priority=9),
    ]
    got = {j["id"] for j in q.gpuq_policy._preempting(jobs, jobs)}
    assert got == {"c1", "window"}
    # without the parent in the queue the old rule holds
    only = [child("c1", priority=-3), rec("window", priority=9)]
    assert {j["id"] for j in q.gpuq_policy._preempting(only, only)} == {"window"}


def test_a_waiting_parent_is_paused_for_its_child_not_requeued(q, monkeypatch):
    """The 12-21 deadlock: running p1 parent, pending p1 children and a p9 window job, 118 GB free."""
    monkeypatch.setattr(q.gpuq_policy, "free_memory_gb", lambda: 118.0)
    now = 100_000.0
    monkeypatch.setattr(q.clock, "now", lambda: now)
    p = parent()
    q._write(q.paths.jobs / "P.json", p)
    q._write(q.paths.jobs / "c1.json", child("c1", submitted=now - 60, mem_gb=56))
    ran = []
    pauser = q.Pauser(p, q.paths.jobs / "P.json")
    monkeypatch.setattr(pauser, "_signal", lambda sig: None)
    monkeypatch.setattr(q, "_execute", lambda job, *a, **k: ran.append(job["id"]))
    owns = q._priority_step(pauser, q.ServingGate(), now)
    assert pauser.paused and ran == ["c1"] and owns is not None
    assert not p.get(
        "requeued_as"
    )  # paused, never stopped: stopping would cancel the children


def test_a_running_p1_job_without_children_is_still_never_paused(q, monkeypatch):
    monkeypatch.setattr(q.gpuq_policy, "free_memory_gb", lambda: 118.0)
    now = 100_000.0
    monkeypatch.setattr(q.clock, "now", lambda: now)
    p = parent()
    q._write(q.paths.jobs / "P.json", p)
    q._write(q.paths.jobs / "w.json", rec("w", priority=9, submitted=now - 5))
    pauser = q.Pauser(p, q.paths.jobs / "P.json")
    monkeypatch.setattr(pauser, "_signal", lambda sig: None)
    monkeypatch.setattr(q, "_execute", lambda *a, **k: None)
    assert q._priority_step(pauser, q.ServingGate(), now) is False
    assert not pauser.paused


def test_a_quality_parent_is_declared_small_and_runs_beside_production(q):
    jid = q.submit(QUALITY, "quality-parent-x", 600, 1, mem_gb=45, long=True)
    rec_ = q._read(q.paths.jobs / f"{jid}.json")
    assert rec_["mem_gb"] == q.PARENT_MEM_GB == 4
    assert rec_["serving_ok"] is True
    other = q.submit(["true"], "plain-x", 20, 1, mem_gb=45)
    assert q._read(q.paths.jobs / f"{other}.json")["mem_gb"] == 45


def test_verify_parent_inside_sh_c_string(q):
    cmd = [
        "/bin/sh",
        "-c",
        "cd /wt && PYTHONPATH=python .venv/bin/python -m yunshu_verify quality /m --base a --cand b",
    ]
    assert q.default_stall_min(cmd) == 180
    assert (
        q.default_stall_min(["/bin/sh", "-c", "python -m yunshu_verify gate /m"]) == 10
    )
    assert q.default_stall_min(["/bin/sh", "-c", "echo 'unbalanced quality yv"]) == 180


def test_hold_filter_keeps_children_on_their_parents_line(q):
    pol = q.gpuq_policy
    now = q.clock.now()
    parent = {
        "id": "p1",
        "state": "running",
        "paused": True,
        "device": "m5",
        "priority": 9,
        "timeout_s": 14400.0,
        "label": "s68-quality3",
        "cwd": "/x/yunshu-build/rsi-wt-s68",
        "started": now - 60,
        "submitted": now - 120,
        "env": {},
    }
    child = {
        "id": "c1",
        "state": "pending",
        "device": "m5",
        "priority": 1,
        "timeout_s": 1200.0,
        "label": "quality-ref0-abc",
        "cwd": "/x/yunshu-build/snapshots/c7ba029f6c44",
        "submitted": now - 30,
        "env": {pol.PARENT_ENV: "p1"},
    }
    assert pol._hold_filter([parent, child], [child], now) == [child]
