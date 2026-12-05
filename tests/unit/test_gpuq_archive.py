"""Finished-job archive: the live scan stays small, history readers still reach archived jobs, queue policy unchanged."""

import importlib
import json
import sys
import time as _time
from pathlib import Path

import pytest

DEV = Path(__file__).resolve().parents[2] / "scripts" / "dev"
NOW = 10_000_000.0
DAY = 86400.0


@pytest.fixture
def gpuq(tmp_path, monkeypatch):
    monkeypatch.setenv("GPUQ_DIR", str(tmp_path))
    sys.path.insert(0, str(DEV))
    import gpuq as module

    module = importlib.reload(module)
    # the host's RAM must not decide a test
    monkeypatch.setattr(module.gpuq_overrun, "budget_gb", lambda r: 1e9)
    monkeypatch.setattr(module.clock, "now", lambda: NOW)
    module.paths.jobs.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(module.gpuq_policy, "HOLD_MAX_S", 0)
    return module


def mk(gpuq, i, **kw):
    j = {
        "id": i,
        "label": i,
        "state": "pending",
        "submitted": NOW - 3600,
        "priority": 0,
        "timeout_s": 3600,
        "cwd": "/x/wt-a",
        "env": {},
        "mem_gb": 0.0,
        **kw,
    }
    gpuq._write(gpuq.paths.jobs / f"{i}.json", j)
    return j


def done(gpuq, i, age_days, **kw):
    end = NOW - age_days * DAY
    return mk(gpuq, i, state="done", started=end - 600, ended=end, rc=0, **kw)


def test_archive_moves_only_old_finished_jobs(gpuq):
    done(gpuq, "old1", 9)
    done(gpuq, "old2", 30)
    done(gpuq, "recent", 2)
    mk(gpuq, "pend")
    # an old but still running job never moves
    mk(gpuq, "run", state="running", started=NOW - 99 * DAY)
    (gpuq.paths.jobs / "old1.json.lock").write_text("")
    assert gpuq.archive_old() == 2
    assert sorted(p.name for p in gpuq.paths.jobs.glob("*.json")) == [
        "pend.json",
        "recent.json",
        "run.json",
    ]
    assert sorted(p.name for p in gpuq.paths.archive.glob("*.json")) == [
        "old1.json",
        "old2.json",
    ]
    assert not (gpuq.paths.jobs / "old1.json.lock").exists()
    assert sorted(j["id"] for j in gpuq._jobs()) == ["pend", "recent", "run"]
    assert json.loads((gpuq.paths.archive / "old1.json").read_text())["state"] == "done"
    assert gpuq.archive_old() == 0  # idempotent
    assert gpuq.archive_old(days=1) == 1  # explicit days: "recent" (2 d) goes too


def test_history_readers_reach_archived_jobs(gpuq):
    done(gpuq, "a-old", 9, label="x-run-7", peak_gb=40.0, overrun_gb=50.0)
    done(gpuq, "a-ancient", 90, label="x-ancient", peak_gb=99.0)
    gpuq.archive_old()
    assert gpuq.job_path("a-old") == gpuq.paths.archive / "a-old.json"
    assert gpuq._read(gpuq.job_path("a-old"))["peak_gb"] == 40.0
    assert gpuq.job_path("missing") == gpuq.paths.jobs / "missing.json"
    ids = {j["id"] for j in (gpuq._jobs() + gpuq.gpuq_jobs._archived())}
    assert "a-old" in ids and "a-ancient" not in ids  # history window is 30 days
    assert "a-old" not in {j["id"] for j in gpuq._jobs()}
    # peak / overrun learning still sees the archived run
    gpuq.gpuq_policy._LEARNED.update(t=-1e18)
    assert (
        gpuq.gpuq_policy._need_gb({"label": "x-run-8", "mem_gb": 1.0})
        >= 50.0 * 1.05 - 0.1
    )
    from gpuq_state import job_files

    assert [p.name for p in job_files(gpuq.paths.jobs)] == [
        "a-ancient.json",
        "a-old.json",
    ]


def test_wait_and_report_find_archived_job(gpuq, capsys):
    done(gpuq, "j1", 12)
    gpuq.archive_old()
    import gpuq_report

    assert [j["id"] for j in gpuq_report.load_jobs(gpuq.paths.jobs)] == ["j1"]
    assert gpuq._read(gpuq.job_path("j1"))["state"] == "done"


def test_costs_load_jobs_reads_archive(gpuq):
    sys.path.insert(0, str(DEV.parents[1] / "python"))
    from yunshu_verify import costs

    done(gpuq, "0101-000000-x", 20)
    gpuq.archive_old()
    assert [j["id"] for j in costs.load_jobs(gpuq.paths.root, "0101")] == [
        "0101-000000-x"
    ]


def test_poll_cost_independent_of_finished_history(gpuq, monkeypatch):
    for n in range(3000):
        done(gpuq, f"f{n}", 20 + n % 5)
    done(gpuq, "keep", 1)
    mk(gpuq, "p1", priority=2)
    assert gpuq.archive_old() == 3000
    assert len(list(gpuq.paths.jobs.glob("*.json"))) == 2
    t = _time.perf_counter()
    for _ in range(200):  # 200 polls: warm lists of the two live jobs
        gpuq._jobs()
        gpuq.gpuq_policy._need_gb({"label": "p1", "mem_gb": 1.0})
    live = _time.perf_counter() - t
    # ~10 ms each at most; 3000 live finished jobs cost ~7 ms per _jobs() before
    assert live < 2.0, live


def test_scan_does_not_read_archive_per_poll(gpuq, monkeypatch):
    for n in range(300):
        done(gpuq, f"o{n}", 20)
    mk(gpuq, "act")
    gpuq.archive_old()
    (gpuq._jobs() + gpuq.gpuq_jobs._archived())
    reads = []
    real = gpuq._read
    monkeypatch.setattr(gpuq.gpuq_jobs, "_read", lambda p: reads.append(p) or real(p))
    for _ in range(20):
        (gpuq._jobs() + gpuq.gpuq_jobs._archived())
    assert not [p for p in reads if "priority_caps" not in str(p)]


def test_queue_policy_unchanged_across_priorities(gpuq):
    """The pick order of the same live set is identical with or without a big archived history."""

    def build():
        for n, pr in enumerate([-1, 0, 3, 1, 5, 2]):
            mk(gpuq, f"q{n}", priority=pr, submitted=NOW - 100 + n)

    build()
    before = [j["id"] for j in gpuq._jobs()]
    for n in range(50):
        done(gpuq, f"h{n}", 40)
    gpuq.archive_old()
    after = [j["id"] for j in gpuq._jobs()]
    assert after == before == ["q4", "q2", "q5", "q3", "q1", "q0"]
    pick = gpuq._pick(gpuq._jobs())
    assert pick["id"] == "q4"


def test_foreign_cpu_excludes_the_daemon_itself(monkeypatch):
    sys.path.insert(0, str(DEV))
    import os

    import gpuq_contention as c

    me = os.getpid()
    rows = f"{me} 1 {me} 0 97.0 100:00.00 /usr/bin/python3\n99999 1 99999 0 5.0 1:00.00 /bin/other\n"
    monkeypatch.setattr(c, "process_snapshot", lambda: rows)
    monkeypatch.setattr(c, "process_args", lambda: {})
    s = c.CpuSampler().sample(pid=None, now=100.0)
    assert [p["pid"] for p in s["top_cpu"]] == [99999]
    assert s["foreign_cpu_pct"] == 5.0
