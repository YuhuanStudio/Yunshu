"""Memory recovery gets one bounded hold per lane release, including when no job fits at timeout."""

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
    import gpuq

    q = importlib.reload(gpuq)
    q.paths.jobs.mkdir(parents=True, exist_ok=True)
    q.paths.logs.mkdir(parents=True, exist_ok=True)
    q.now = [NOW]
    monkeypatch.setattr(q.clock, "now", lambda: q.now[0])
    monkeypatch.setattr(q.gpuq_policy, "MEM_HOLD_MAX_S", 60.0)
    monkeypatch.setattr(q.gpuq_policy, "_need_gb", lambda j: j["mem_gb"])
    return q


def add(q, jid, priority, mem_gb, **kw):
    job = {
        "id": jid,
        "label": jid,
        "state": "pending",
        "submitted": NOW - 10,
        "priority": priority,
        "mem_gb": mem_gb,
        "timeout_s": 1200,
        "cwd": "/x",
        "env": {"GPUQ_OWNER": "test"},
        "device": "m5",
        **kw,
    }
    q._write(q.paths.jobs / f"{jid}.json", job)
    return job


def memory(q, monkeypatch, free=40.0):
    room = [free]
    monkeypatch.setattr(
        q.gpuq_policy,
        "_blocker",
        lambda j, g, cpu=True: "mem" if j["mem_gb"] > room[0] else None,
    )
    return room


def test_a_continuously_fitting_winner_is_claimed_at_timeout(q, monkeypatch):
    """Control: the old policy starts this winner; there is no second admission check in _claim."""
    memory(q, monkeypatch)
    big, small = add(q, "big", 5, 53), add(q, "small", 4, 21, serving_ok=True)
    gate = q.ServingGate()
    assert q._admit([big, small], gate) is None
    q.now[0] += 61
    winner = q._admit([big, small], gate)
    assert winner is small
    assert q._claim(winner, "m5")
    assert q._read(q.paths.jobs / "small.json")["state"] == "running"


def test_a_fit_after_an_empty_timeout_is_not_held_again(q, monkeypatch):
    """The timeout returned None, not an unstarted winner: no candidate fitted on that tick."""
    room = memory(q, monkeypatch, free=20)
    big, small = add(q, "big", 5, 53), add(q, "small", 4, 21, serving_ok=True)
    gate = q.ServingGate()
    assert q._admit([big, small], gate) is None
    q.now[0] += 61
    assert q._admit([big, small], gate) is None
    assert big["mem_hold_started"] is None
    # A new snapshot, just as the daemon reads on each tick (and after a restart).
    jobs = [q._read(q.paths.jobs / f"{jid}.json") for jid in ("big", "small")]
    room[0] = 30
    q.now[0] += 2
    winner = q._admit(jobs, gate)
    assert winner is jobs[1]
    assert q._claim(winner, "m5")


def test_repeated_ticks_do_not_renew_a_hold_without_a_release(q, monkeypatch):
    memory(q, monkeypatch)
    big, small = add(q, "big", 5, 53), add(q, "small", 4, 21)
    jobs, gate = [big, small], q.ServingGate()
    assert q._admit(jobs, gate) is None
    q.now[0] += 61
    for _ in range(5):
        assert q._admit(jobs, gate) is small
        q.now[0] += 2
    # The M3 lane returning memory does not renew the M5 hold.
    jobs.append(
        add(q, "m3", 0, 0, device="m3", state="done", started=NOW, ended=q.now[0])
    )
    assert q._admit(jobs, gate) is small


def test_1111_probe_gets_a_fresh_hold_after_each_smaller_job(q, monkeypatch):
    room = memory(q, monkeypatch, free=34)
    big = add(q, "probe", 3, 60)
    small = [add(q, f"small-{i}", 2, 14) for i in range(4)]
    jobs, gate = [big, *small], q.ServingGate()
    for job in small[:3]:
        assert q._admit(jobs, gate) is None
        q.now[0] += 61
        assert q._admit(jobs, gate) is job
        assert q._claim(job, "m5")
        q.now[0] += 10
        job.update(state="done", ended=q.now[0])
        q._write(q.paths.jobs / f"{job['id']}.json", job)
    assert q._admit(jobs, gate) is None
    # On the next release, the delayed memory returns within the hold: the probe wins.
    q.now[0] += 20
    room[0] = 80
    assert q._admit(jobs, gate) is big


def test_a_small_winner_keeps_its_quiet_cpu_window_after_timeout(q, monkeypatch):
    from types import SimpleNamespace

    memory(q, monkeypatch)
    big = add(q, "big", 5, 53)
    small = add(q, "small", 4, 21, quiet=True)
    gate = q.ServingGate()
    gate.cpu = SimpleNamespace()
    monkeypatch.setattr(
        q.gpuq_policy,
        "_cpu_blocker",
        lambda j, g: "cpu" if q.now[0] - j["quiet_hold_started"] < 10 else None,
    )
    assert q._admit([big, small], gate) is None
    q.now[0] += 61
    assert q._admit([big, small], gate) is None
    assert small["quiet_hold_started"] == q.now[0]
    for _ in range(5):
        q.now[0] += 2
        winner = q._admit([big, small], gate)
    assert winner is small


def test_a_head_above_the_known_serving_capacity_never_holds(q, monkeypatch):
    memory(q, monkeypatch)
    big, small = add(q, "big", 5, 53), add(q, "small", 4, 21, serving_ok=True)
    gate = q.ServingGate(fetch=lambda *a, **k: False)
    gate.configure({"urls": ["http://production"], "reserve_gb": 16})
    gate.fetch_off = lambda *a: False
    # 128 GB total, 64 GB production footprint: at most 48 GB beside it.
    gate._memory = {
        "http://production": {"total_bytes": 128e9, "footprint_bytes": 64e9}
    }
    assert q._admit([big, small], gate) is small
    assert big.get("mem_hold_started") is None


def test_a_head_inside_serving_capacity_still_gets_memory_recovery(q, monkeypatch):
    memory(q, monkeypatch)
    big, small = add(q, "big", 5, 53), add(q, "small", 4, 21)
    gate = q.ServingGate(fetch=lambda *a, **k: False)
    gate.configure({"urls": ["http://production"], "reserve_gb": 16})
    gate.fetch_off = lambda *a: False
    gate._memory = {
        "http://production": {"total_bytes": 128e9, "footprint_bytes": 32e9}
    }
    assert q._admit([big, small], gate) is None
    q.now[0] += 61
    assert q._admit([big, small], gate) is small


def test_a_window_only_head_does_not_take_another_heads_memory_recovery(q, monkeypatch):
    memory(q, monkeypatch, free=30)
    huge = add(q, "huge", 5, 53)
    mid, small = add(q, "mid", 4, 40), add(q, "small", 3, 21)
    gate = q.ServingGate(fetch=lambda *a, **k: False)
    gate.configure({"urls": ["http://production"], "reserve_gb": 16})
    gate.fetch_off = lambda *a: False
    gate._memory = {
        "http://production": {"total_bytes": 128e9, "footprint_bytes": 64e9}
    }
    assert q._admit([huge, mid, small], gate) is None
    assert huge.get("mem_hold_started") is None
    assert mid["mem_hold_started"] == NOW
    q.now[0] += 61
    assert q._admit([huge, mid, small], gate) is small


def test_unloaded_production_can_give_the_head_its_recovery_hold(q, monkeypatch):
    memory(q, monkeypatch)
    big, small = add(q, "big", 5, 53), add(q, "small", 4, 21)
    gate = q.ServingGate(fetch=lambda *a, **k: False)
    gate.configure({"urls": ["http://production"], "reserve_gb": 16})
    gate.fetch_off = lambda *a: True
    # A sample taken before unload must not suppress the hold after unload.
    gate._memory = {
        "http://production": {"total_bytes": 128e9, "footprint_bytes": 64e9}
    }
    assert q._admit([big, small], gate) is None


@pytest.mark.parametrize("background", [False, True])
def test_status_poll_collects_capacity_without_an_additional_request(
    q, monkeypatch, background
):
    import io
    import json
    import urllib.request

    status = {
        "requests": {"active": 1, "items": [{"actor": "key:worker"}]},
        "memory": {"total_bytes": 128e9, "footprint_bytes": 64e9, "cache_bytes": 4e9},
    }
    seen = []

    def urlopen(req, timeout):
        seen.append(req.full_url)
        return io.BytesIO(json.dumps(status).encode())

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    gate = q.ServingGate()
    gate.configure(
        {
            "urls": ["http://production"],
            "reserve_gb": 16,
            "background_actors": ["key:worker"] if background else [],
        }
    )
    assert gate.poll() is True
    assert gate.is_busy(strict=False) is not background
    assert gate.memory_capacity_gb == 52
    assert seen == ["http://production/v1/yunshu/status"]

    # A failed status poll clears the old sample instead of retaining its capacity.
    def fail(*a, **kw):
        raise TimeoutError

    monkeypatch.setattr(urllib.request, "urlopen", fail)
    assert gate.poll() is True
    assert gate.memory_capacity_gb is None


@pytest.mark.parametrize(
    "sample",
    [
        {},
        {"total_bytes": 128e9},
        {"total_bytes": 128e9, "footprint_bytes": None},
        {"total_bytes": 0, "footprint_bytes": 64e9},
        {"total_bytes": "bad", "footprint_bytes": 64e9},
        {"total_bytes": 128e9, "footprint_bytes": float("nan")},
        {"total_bytes": 128e9, "footprint_bytes": float("inf")},
        {"total_bytes": 128e9, "footprint_bytes": -1},
        {"total_bytes": 128e9, "footprint_bytes": 64e9, "cache_bytes": -1},
    ],
)
def test_unknown_serving_memory_keeps_the_bounded_hold(q, monkeypatch, sample):
    memory(q, monkeypatch)
    big, small = add(q, "big", 5, 53), add(q, "small", 4, 21)
    gate = q.ServingGate(fetch=lambda *a, **k: False)
    gate.configure({"urls": ["http://production"], "reserve_gb": 16})
    gate.fetch_off = lambda *a: False
    gate._memory = {"http://production": sample}
    assert gate.memory_capacity_gb is None
    assert q._admit([big, small], gate) is None
    q.now[0] += 61
    assert q._admit([big, small], gate) is small


def test_every_serving_process_counts_and_missing_samples_disable_the_bound(q):
    gate = q.ServingGate()
    gate.configure({"urls": ["http://one", "http://two"], "reserve_gb": 16})
    gate._memory = {"http://one": {"total_bytes": 128e9, "footprint_bytes": 32e9}}
    assert gate.memory_capacity_gb is None
    gate._memory["http://two"] = {"total_bytes": 128e9, "footprint_bytes": 32e9}
    assert gate.memory_capacity_gb == 48
    gate.cfg["activity_files"] = ["local-server.json"]
    assert gate.memory_capacity_gb is None
