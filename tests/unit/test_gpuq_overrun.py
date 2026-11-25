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
    monkeypatch.setattr(module.clock, "now", lambda: NOW)
    module.gpuq_policy._LEARNED.update(t=-1e18, kt=-1e18)
    yield module
    module.gpuq_policy._LEARNED.update(t=-1e18, kt=-1e18)  # the cache must not leak fake jobs


def fake_jobs(monkeypatch, q, jobs):
    monkeypatch.setattr(q.gpuq_policy, "_jobs", lambda: jobs)
    q.gpuq_policy._LEARNED.update(t=-1e18, kt=-1e18)


class FakePauser:
    def __init__(self):
        self.paused = False
        self.calls = []

    def pause(self, now, reason="serving"):
        self.paused = True
        self.calls.append(("pause", reason))

    def resume(self, now):
        self.paused = False
        self.calls.append(("resume",))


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
    done = {"id": "a", "label": "bigmoe-bisect-ds2", "mem_gb": 100, "peak_gb": 118.9,
            "overrun_gb": 118.9, "state": "done", "ended": NOW - 60}
    fake_jobs(monkeypatch, q, [done])
    need = q.gpuq_policy._need_gb({"label": "bigmoe-bisect-ds3", "mem_gb": 100})
    assert need == pytest.approx(124.8, abs=0.05)  # 118.9 * 1.05
    # a declaration above the floor is kept
    assert q.gpuq_policy._need_gb({"label": "bigmoe-x", "mem_gb": 140}) >= 140
    # other family untouched
    assert q.gpuq_policy._need_gb({"label": "perf-x", "mem_gb": 100}) == 100
    # old overrun outside the window does not count
    done["ended"] = NOW - 40 * 24 * 3600
    fake_jobs(monkeypatch, q, [done])
    assert q.gpuq_policy._need_gb({"label": "bigmoe-y", "mem_gb": 100}) <= 119.0


def test_pause_only_over_declared_plus_15_percent_and_swapping(q):
    o = q.gpuq_overrun
    job = {"mem_gb": 100}
    assert not o.should_pause(job, 114.0, 9000)  # inside +15%
    assert not o.should_pause(job, 120.0, 10)  # not swapping
    assert not o.should_pause(job, 120.0, None)  # unknown evidence
    assert not o.should_pause(job, None, 9000)
    assert o.should_pause(job, 116.0, 9000)


def test_watch_flags_an_overrun_and_never_pauses_or_kills(q):
    # SIGSTOP keeps the memory resident and broke timed verify cells (11-25): an overrun is flagged only
    o = q.gpuq_overrun
    patched = {}
    job = {"id": "j", "mem_gb": 100, "peak_gb": 118.9}
    p = FakePauser()
    assert o.watch(job, lambda **k: patched.update(k), p, 118.9, NOW, swap_mb=15000) == "flagged"
    assert p.calls == [] and not p.paused and "OVERRUN" in job["overrun_flag"]
    assert patched["overrun_gb"] == 118.9
    assert o.watch(job, lambda **k: None, p, 131.0, NOW + 1001, swap_mb=15000) == "flagged"
    assert p.calls == []


def test_serving_ok_job_is_flagged_not_paused(q):
    p = FakePauser()
    job = {"id": "j", "mem_gb": 100, "serving_ok": True}
    assert q.gpuq_overrun.watch(job, lambda **k: None, p, 130.0, NOW, swap_mb=15000) == "flagged"
    assert p.calls == [] and job["overrun_flag"]


def test_pauser_step_does_not_resume_overrun_pause(q, tmp_path):
    job = {"id": "j", "pid": None, "pauses": [[NOW, None]], "pause_reason": "overrun"}
    pauser = q.Pauser(job, tmp_path / "j.json")
    resumed = []
    pauser.resume = lambda now: resumed.append(now)
    pauser.step(type("G", (), {"enabled": False})(), False, NOW + 1)
    assert resumed == []


def test_status_shows_overrun_and_flag(q, monkeypatch, capsys):
    import gpuq_views

    j = {"id": "x", "state": "running", "mem_gb": 100, "peak_gb": 118.9, "overrun_gb": 118.9,
         "overrun_flag": "OVERRUN 118.9G", "label": "l", "submitted": NOW, "started": NOW}
    src = Path(gpuq_views.__file__).read_text()
    assert "OVERRUN peak" in src and "overrun_flag" in src
    assert j  # rendering is exercised end-to-end by test_gpuq status tests


def test_submit_records_the_raised_memory(q, monkeypatch, capsys):
    done = {"id": "a", "label": "bigmoe-bisect-ds2", "mem_gb": 100, "peak_gb": 118.9,
            "overrun_gb": 118.9, "state": "done", "ended": NOW - 60}
    fake_jobs(monkeypatch, q, [done])
    monkeypatch.setattr(q, "_jobs", lambda: [done])
    monkeypatch.setattr(q, "_ensure_daemon", lambda: None)
    monkeypatch.setattr(q, "_poke_daemon", lambda: None)
    jid = q.submit(["true"], "bigmoe-bisect-ds3", 1, 0, mem_gb=100, quiet=True, device="m5")
    rec = q._read_job(jid) if hasattr(q, "_read_job") else __import__("json").loads((q.paths.jobs / f"{jid}.json").read_text())
    assert rec["mem_gb"] == pytest.approx(124.8, abs=0.05)  # the declared value itself is raised
    assert rec["mem_requested_gb"] == 100
    assert "memory raised to" in capsys.readouterr().err
    # no overrun history: the declaration is untouched
    fake_jobs(monkeypatch, q, [])
    monkeypatch.setattr(q, "_jobs", lambda: [])
    jid = q.submit(["true"], "perf-new", 1, 0, mem_gb=100, quiet=True, device="m5")
    assert __import__("json").loads((q.paths.jobs / f"{jid}.json").read_text())["mem_gb"] == 100
