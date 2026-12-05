"""gpuq memory overrun: stamp, planned raise (+5%), pause / flag while swapping, never killed (VERIFY2 b54)."""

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
    module.real_budget_gb = module.gpuq_overrun.budget_gb
    # the host's RAM must not decide a test
    monkeypatch.setattr(module.gpuq_overrun, "budget_gb", lambda r: 1e9)
    monkeypatch.setattr(module.clock, "now", lambda: NOW)
    module.gpuq_policy._LEARNED.update(t=-1e18)
    yield module
    module.gpuq_policy._LEARNED.update(t=-1e18)  # the cache must not leak fake jobs


def fake_jobs(monkeypatch, q, jobs):
    monkeypatch.setattr(q.gpuq_policy, "_jobs", lambda: jobs)
    q.gpuq_policy._LEARNED.update(t=-1e18)


def test_overrun_of_only_when_peak_exceeds_declaration(q):
    o = q.gpuq_overrun
    assert o.overrun_of({"mem_gb": 100, "peak_gb": 118.9}) == 118.9
    assert o.overrun_of({"mem_gb": 100, "peak_gb": 99}) == 0.0
    assert o.overrun_of({"mem_gb": 0, "peak_gb": 5}) == 0.0
    assert o.overrun_of({"mem_gb": 100}) == 0.0


def test_stamp_records_once_per_new_peak(q):
    got = []
    job = {"mem_gb": 100, "peak_gb": 118.9}
    assert q.gpuq_overrun.stamp(job, lambda **k: got.append(k))
    assert job["overrun_gb"] == 118.9 and got == [{"overrun_gb": 118.9}]
    assert not q.gpuq_overrun.stamp(job, lambda **k: got.append(k))
    job["peak_gb"] = 125.0
    assert q.gpuq_overrun.stamp(job, lambda **k: got.append(k))


def test_later_submission_planned_at_peak_plus_5_percent(q, monkeypatch):
    done = {
        "id": "a",
        "label": "bigmoe-bisect-2",
        "mem_gb": 100,
        "peak_gb": 118.9,
        "overrun_gb": 118.9,
        "state": "done",
        "ended": NOW - 60,
    }
    monkeypatch.setattr(q.gpuq_overrun, "budget_gb", lambda r: 200.0)
    fake_jobs(monkeypatch, q, [done])
    need = q.gpuq_policy._need_gb({"label": "bigmoe-bisect-3", "mem_gb": 100})
    assert need == pytest.approx(124.8, abs=0.05)  # 118.9 * 1.05
    # a declaration above the floor is kept
    assert q.gpuq_policy._need_gb({"label": "bigmoe-bisect-4", "mem_gb": 140}) >= 140
    # other workload untouched (also the same first label token)
    assert q.gpuq_policy._need_gb({"label": "perf-x", "mem_gb": 100}) == 100
    assert q.gpuq_policy._need_gb({"label": "bigmoe-other", "mem_gb": 100}) == 100
    # old overrun outside the window does not count
    done["ended"] = NOW - 40 * 24 * 3600
    fake_jobs(monkeypatch, q, [done])
    assert q.gpuq_policy._need_gb({"label": "bigmoe-bisect-5", "mem_gb": 100}) == 100


def test_raise_is_capped_at_the_machine_budget_and_still_admitted(q, monkeypatch):
    # 11-25 review: an uncapped raise (118.9 * 1.05 = 124.8 on a 128 GB host with a 16 GB reserve) can never be admitted by mem_blocked
    done = {
        "id": "a",
        "label": "bigmoe-bisect-2",
        "mem_gb": 100,
        "peak_gb": 118.9,
        "overrun_gb": 118.9,
        "state": "done",
        "ended": NOW - 60,
    }
    monkeypatch.setattr(
        q.gpuq_overrun, "_HW", {"hw.memsize": 128e9, "iogpu.wired_limit_mb": 0.0}
    )
    monkeypatch.setattr(q.gpuq_overrun, "budget_gb", q.real_budget_gb)
    monkeypatch.setattr(q.gpuq_policy, "_reserve_gb", lambda: 16.0)
    fake_jobs(monkeypatch, q, [done])
    cap = (128.0 - 16.0) * q.gpuq_overrun.ADMIT_SHARE
    planned = q.gpuq_policy._need_gb({"label": "bigmoe-bisect-3", "mem_gb": 100})
    assert planned == pytest.approx(cap)
    # a declaration is never lowered
    assert q.gpuq_policy._need_gb({"label": "bigmoe-bisect-3", "mem_gb": 120}) == 120
    # the wired limit also caps
    monkeypatch.setitem(q.gpuq_overrun._HW, "iogpu.wired_limit_mb", 90_000.0)
    assert q.gpuq_overrun.budget_gb(16.0) == pytest.approx(90_000 * 1048576 / 1e9)
    monkeypatch.setitem(q.gpuq_overrun._HW, "iogpu.wired_limit_mb", 0.0)
    # admission: an idle 128 GB host (about 92% free) admits the capped job, and also a record written before the cap existed
    gate = q.ServingGate()
    gate.configure({"reserve_gb": 16.0})
    idle = lambda: 126.0  # noqa: E731
    assert not q.gpuq_policy.mem_blocked(
        {"mem_gb": planned, "mem_requested_gb": 100}, gate, idle
    )
    assert not q.gpuq_policy.mem_blocked(
        {"mem_gb": 124.8, "mem_requested_gb": 100}, gate, idle
    ), "an old uncapped record heals at admission"
    assert q.gpuq_policy.mem_blocked({"mem_gb": 124.8}, gate, idle), (
        "a record without a request is taken as declared"
    )
    # a job that was admitted before is still admitted after its overrun is stamped (declared 100 fit)
    assert not q.gpuq_policy.mem_blocked(
        {"mem_gb": 100, "mem_requested_gb": 100}, gate, idle
    )


def test_ab_jobs_of_other_models_do_not_inherit_a_big_peak(q, monkeypatch):
    big = {
        "id": "a",
        "label": "ab-pub-live-r1",
        "workload": "qwen3.8-27b",
        "mem_gb": 70,
        "peak_gb": 85.0,
        "overrun_gb": 85.0,
        "state": "done",
        "ended": NOW - 600,
    }
    monkeypatch.setattr(q.gpuq_overrun, "budget_gb", lambda r: 200.0)
    fake_jobs(monkeypatch, q, [big])
    small = {"label": "ab-pub-live-r1", "workload": "qwen3.5-0.8b", "mem_gb": 4}
    assert q.gpuq_policy._need_gb(small) == 4
    assert q.gpuq_policy._need_gb({"label": "ab-other-r1", "mem_gb": 4}) == 4
    same = {"label": "ab-pub-live-r2", "workload": "qwen3.8-27b", "mem_gb": 70}
    # same model: learned (run counter ignored)
    assert q.gpuq_policy._need_gb(same) == pytest.approx(89.25, abs=0.1)
    # mixed priorities do not matter: learning is per workload, never per priority
    for pr in (-1, 0, 2):
        assert q.gpuq_policy._need_gb({**small, "priority": pr}) == 4


def test_flag_only_over_declared_plus_15_percent_and_swapping(q):
    o = q.gpuq_overrun
    job = {"mem_gb": 100}
    assert not o.should_flag(job, 114.0, 9000)  # inside +15%
    assert not o.should_flag(job, 120.0, 10)  # not swapping
    assert not o.should_flag(job, 120.0, None)  # unknown evidence
    assert not o.should_flag(job, None, 9000)
    assert o.should_flag(job, 116.0, 9000)
    # the baseline is what the submitter asked for, not the raised number
    assert not o.should_flag({"mem_gb": 124.8, "mem_requested_gb": 100}, 114.0, 9000)
    assert o.should_flag({"mem_gb": 124.8, "mem_requested_gb": 100}, 116.0, 9000)


def test_watch_flags_an_overrun_and_never_pauses_or_kills(q):
    # SIGSTOP keeps the memory resident and broke timed verify cells (11-25): an overrun is flagged only
    o = q.gpuq_overrun
    patched = {}
    job = {"id": "j", "mem_gb": 100, "peak_gb": 118.9}
    assert (
        o.watch(job, lambda **k: patched.update(k), 118.9, NOW, swap_mb=15000)
        == "flagged"
    )
    assert "OVERRUN" in job["overrun_flag"] and patched["overrun_gb"] == 118.9
    assert o.watch(job, lambda **k: None, 131.0, NOW + 1001, swap_mb=15000) == "flagged"


def test_serving_ok_job_is_flagged(q):
    job = {"id": "j", "mem_gb": 100, "serving_ok": True}
    assert (
        q.gpuq_overrun.watch(job, lambda **k: None, 130.0, NOW, swap_mb=15000)
        == "flagged"
    )
    assert job["overrun_flag"]


def test_status_shows_overrun_and_flag(q, monkeypatch, capsys):
    j = {
        "id": "x",
        "state": "running",
        "mem_gb": 112,
        "mem_requested_gb": 100,
        "peak_gb": 118.9,
        "overrun_gb": 118.9,
        "overrun_flag": "OVERRUN 118.9G x1.15",
        "label": "l",
        "submitted": NOW,
        "started": NOW,
        "pid": 1,
        "priority": 0,
        "timeout_s": 600,
        "device": "m5",
        "cmd": ["true"],
    }
    monkeypatch.setattr(q, "_jobs", lambda: [j])
    import gpuq_views

    monkeypatch.setattr(gpuq_views, "_jobs", lambda: [j], raising=False)
    q.status()
    out = capsys.readouterr().out
    assert (
        "OVERRUN peak 118.9G > declared 100G" in out and "OVERRUN 118.9G x1.15" in out
    )


def test_submit_records_the_raised_memory(q, monkeypatch, capsys):
    done = {
        "id": "a",
        "label": "bigmoe-bisect-2",
        "mem_gb": 100,
        "peak_gb": 118.9,
        "overrun_gb": 118.9,
        "state": "done",
        "ended": NOW - 60,
    }
    monkeypatch.setattr(q.gpuq_overrun, "budget_gb", lambda r: 200.0)
    fake_jobs(monkeypatch, q, [done])
    monkeypatch.setattr(q, "_jobs", lambda: [done])
    monkeypatch.setattr(q, "_ensure_daemon", lambda: None)
    monkeypatch.setattr(q, "_poke_daemon", lambda: None)
    jid = q.submit(
        ["true"], "bigmoe-bisect-3", 1, 0, mem_gb=100, quiet=True, device="m5"
    )
    rec = (
        q._read_job(jid)
        if hasattr(q, "_read_job")
        else __import__("json").loads((q.paths.jobs / f"{jid}.json").read_text())
    )
    # the declared value itself is raised
    assert rec["mem_gb"] == pytest.approx(124.8, abs=0.05)
    assert rec["mem_requested_gb"] == 100
    assert "memory raised to" in capsys.readouterr().err
    # no overrun history: the declaration is untouched
    fake_jobs(monkeypatch, q, [])
    monkeypatch.setattr(q, "_jobs", lambda: [])
    jid = q.submit(["true"], "perf-new", 1, 0, mem_gb=100, quiet=True, device="m5")
    assert (
        __import__("json").loads((q.paths.jobs / f"{jid}.json").read_text())["mem_gb"]
        == 100
    )


def test_need_gb_scans_the_archive_once_per_cache_window(q, monkeypatch):
    # review 13: _need_gb ran per pending job per poll and rescanned the whole archive each call
    calls = []
    monkeypatch.setattr(q.gpuq_policy, "_jobs", lambda: calls.append(1) or [])
    monkeypatch.setattr(q.gpuq_policy, "_archived", lambda: [])
    q.gpuq_policy._LEARNED.update(t=-1e18)
    for i in range(50):
        q.gpuq_policy._need_gb({"label": f"w-{i}x", "mem_gb": 4})
    assert len(calls) == 1


def test_workload_buckets_real_queue_labels(q):
    w = q.gpuq_policy._workload
    # the 11-25 incident pair
    assert (
        w({"label": "bigmoe-bisect-ds2"})
        == w({"label": "bigmoe-bisect-ds3"})
        == w({"label": "bigmoe-bisect-ds"})
    )
    assert w({"label": "ab-slicej-fn-a0.a1"}) != w(
        {"label": "ab-slicej-fn-a0.a1", "workload": "qwen3.5-0.8b"}
    )
    assert w({"label": "infra-gate-01422119-serve-27b-45982"}) == w(
        {"label": "infra-gate-01634292-serve-27b-8635"}
    )
    assert w({"label": "ane2-off-1024-r0"}) == w({"label": "ane2-off-1024-r1"})
    assert w({"label": "ab-n6-fn-k.dec-ref-1of2"}) != w(
        {"label": "ab-n6-27b-mtp-k.dec-base-0of1"}
    )
    assert w({"label": "ab-pub-27b-speed.pairs"}) != w(
        {"label": "ab-pub-9b-speed.pairs"}
    )
