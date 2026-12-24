"""Operation-count scaling guards for the gpuq daemon scans (n / 4n / 16n must grow ~linearly, not quadratically)."""

import importlib
import json
import sys
from pathlib import Path

import pytest

DEV = Path(__file__).resolve().parents[2] / "scripts" / "dev"
NOW = 1_000_000.0
H = 3600.0
SIZES = (100, 400, 1600)


@pytest.fixture
def q(tmp_path, monkeypatch):
    monkeypatch.setenv("GPUQ_DIR", str(tmp_path))
    sys.path.insert(0, str(DEV))
    import gpuq as module

    module = importlib.reload(module)
    monkeypatch.setattr(module.gpuq_policy, "_patch_job", lambda *a, **k: None)
    monkeypatch.setattr(module.gpuq_policy, "_dlog", lambda *a, **k: None)
    return module


def _linear(counts):
    """16x the input may cost at most ~24x the operations (linear + noise), where quadratic costs 256x."""
    assert counts[1] <= counts[0] * 4 * 1.5 + 50, counts
    assert counts[2] <= counts[0] * 16 * 1.5 + 200, counts


def _job(i, line, label, wait, prio=-1, state="pending"):
    return {
        "id": f"j{i}",
        "label": label,
        "state": state,
        "submitted": NOW - wait,
        "priority": prio,
        "cwd": f"/b/snapshots/{i:08x}",
        "env": {"YV_LINE": line},
    }


def test_reap_superseded_label_key_calls_linear(q, monkeypatch):
    pol = q.gpuq_policy
    calls = [0]
    real = pol._label_key

    def counted(label):
        calls[0] += 1
        return real(label)

    monkeypatch.setattr(pol, "_label_key", counted)
    out = []
    for p in SIZES:
        jobs = [_job(i, "line-a", f"cell-{i}", 10 * H) for i in range(p)]
        jobs += [
            _job(p + i, "line-a", f"live-{i}", 1, prio=1, state="done")
            for i in range(p)
        ]
        calls[0] = 0
        pol.reap_superseded(jobs, NOW)
        out.append(calls[0])
    _linear(out)


def test_reap_superseded_newest_on_other_tree_wins(q):
    pol = q.gpuq_policy
    old = _job(1, "line-a", "ab-cell-aaaaaaa", 10 * H)
    same_tree = {**_job(2, "line-a", "ab-cell-bbbbbbb", 5 * H), "cwd": old["cwd"]}
    newer = _job(3, "line-a", "ab-cell-ccccccc", 1 * H)
    other_line = _job(4, "line-b", "ab-cell-ddddddd", 0.5 * H)
    jobs = [old, same_tree, newer, other_line]
    pol.reap_superseded(jobs, NOW)
    assert old["cancel"] and "j3" in old["cancel_reason"]
    assert not newer.get("cancel") and not other_line.get("cancel")
    only_same = [
        _job(5, "line-a", "k", 10 * H),
        {**_job(6, "line-a", "k", 1 * H), "cwd": "/b/snapshots/00000005"},
    ]
    pol.reap_superseded(only_same, NOW)
    assert not only_same[0].get("cancel")


def _write_jobs(q, n_final, n_active=3):
    q.paths.jobs.mkdir(parents=True, exist_ok=True)
    for i in range(n_final):
        q._write(
            q.paths.jobs / f"f{i}.json",
            {**_job(i, "l", f"f{i}", 100, state="done"), "started": 1.0, "ended": 2.0},
        )
    for i in range(n_active):
        q._write(
            q.paths.jobs / f"a{i}.json",
            {**_job(10**6 + i, "l", f"a{i}", 100, prio=1), "id": f"a{i}"},
        )


class _StopError(Exception):
    pass


def _run_ticks(q, monkeypatch, n_ticks, on_tick=None, draining=False):
    """Run daemon() for n_ticks ticks; returns the _jobs() call count at each tick end."""
    ends = []
    real = q._jobs
    seen = [0]
    monkeypatch.setattr(q, "_jobs", lambda: seen.__setitem__(0, seen[0] + 1) or real())

    def wait(timeout, seen_mtime):
        ends.append(seen[0])
        if on_tick:
            on_tick(len(ends))
        if len(ends) == n_ticks:
            raise _StopError
        return seen_mtime

    monkeypatch.setattr(q, "_wake_wait", wait)
    monkeypatch.setattr(q, "_draining", lambda: draining)
    monkeypatch.setattr(q, "ServingGate", q.ServingGate)
    with pytest.raises(_StopError):
        q.daemon()
    return ends


def test_daemon_tick_takes_one_job_snapshot(q, monkeypatch):
    """A tick that runs the cancel sweep and the m5 lane admission (nothing admitted) copies the job rows once."""
    _write_jobs(q, 50, n_active=0)
    # a pending job that no lane can take (m3 device, m3 not eligible) keeps the m5 admission path off its row
    q._write(
        q.paths.jobs / "c.json",
        {**_job(900, "l", "c", 100, prio=1), "id": "c", "cancel": True},
    )
    monkeypatch.setattr(q, "_m3_owner_idle", lambda: False)
    ends = _run_ticks(q, monkeypatch, 4)
    per_tick = [b - a for a, b in zip(ends, ends[1:], strict=False)]
    assert per_tick and all(n <= 1 for n in per_tick), ends
    # the sweep ran on the snapshot
    assert q._read(q.paths.jobs / "c.json")["state"] == "cancelled"


def test_idle_exit_rereads_jobs_so_a_late_submit_is_not_stranded(q, monkeypatch):
    """A job landing after the tick snapshot but before the idle-exit return keeps the daemon alive (F1)."""
    _write_jobs(q, 3, n_active=0)
    monkeypatch.setattr(q, "IDLE_EXIT_S", -1)  # idle immediately
    monkeypatch.setattr(
        q,
        "_admit",
        lambda *a, **k: (
            q._write(
                q.paths.jobs / "late.json",
                {**_job(901, "l", "late", 5, prio=1), "id": "late"},
            )
            or None
        ),
    )
    monkeypatch.setattr(q, "_m3_owner_idle", lambda: False)
    ends = []
    monkeypatch.setattr(
        q,
        "_wake_wait",
        lambda t, s: (
            ends.append(1),
            (_ for _ in ()).throw(_StopError()) if len(ends) > 2 else s,
        )[1],
    )
    # the daemon did not return at the first idle check: it saw the late pending job
    with pytest.raises(_StopError):
        q.daemon()
    assert len(ends) >= 1


def test_dir_change_does_not_restat_finished_files(q, monkeypatch):
    """A job-file write bumps the directory mtime; the rescan stats only unfinished jobs and new names."""
    import os

    stats = [0]
    real_scandir = os.scandir

    class Entry:
        def __init__(self, e):
            self._e = e
            self.name = e.name

        def is_file(self):
            return self._e.is_file()

        def stat(self):
            stats[0] += 1
            return self._e.stat()

    class Scan:
        def __init__(self, path):
            self._it = real_scandir(path)

        def __enter__(self):
            return (Entry(e) for e in self._it.__enter__())

        def __exit__(self, *a):
            return self._it.__exit__(*a)

    out = []
    for n in SIZES:
        # fresh cache per size
        q.gpuq_jobs._JOBS_CACHE.update(dir=None, key=None, t=0.0, files={})
        for f in list(q.paths.jobs.glob("*.json")):
            f.unlink()
        _write_jobs(q, n)
        q.gpuq_jobs._job_protos()
        q._write(
            q.paths.jobs / "a0.json",
            {**_job(10**6, "l", "a0", 100, prio=1), "id": "a0", "note": n},
        )
        monkeypatch.setattr(os, "scandir", Scan)
        stats[0] = 0
        _v, protos = q.gpuq_jobs._job_protos()
        monkeypatch.setattr(os, "scandir", real_scandir)
        # the changed active file is picked up
        assert any(d.get("note") == n for d, _ in protos)
        out.append(stats[0])
    assert max(out) <= 10, out


def _archive(q, n, age_days, prefix="x"):
    q.paths.archive.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        j = {
            **_job(i, "l", f"{prefix}-{i}", 100, state="done"),
            "id": f"{prefix}{i}",
            "started": 1.0,
        }
        j["ended"] = j["submitted"] = NOW - age_days * 86400
        q._write(q.paths.archive / f"{prefix}{i}.json", j)
        import os

        t = NOW - age_days * 86400
        os.utime(q.paths.archive / f"{prefix}{i}.json", (t, t))


def test_submit_history_parses_only_recent_archive_files(q, monkeypatch):
    """The submit path (learned timeout, 7 days) parses a constant set of recent files however big the 30-day archive is."""
    monkeypatch.setattr(q.clock, "now", lambda: NOW)
    reads = []
    real = q.gpuq_jobs._read
    monkeypatch.setattr(q.gpuq_jobs, "_read", lambda p: reads.append(str(p)) or real(p))
    out = []
    for n in SIZES:
        for f in (
            list(q.paths.archive.glob("*.json")) if q.paths.archive.exists() else []
        ):
            f.unlink()
        _archive(q, n, age_days=15)
        _archive(q, 5, age_days=1, prefix="r")
        q.gpuq_jobs._ARCHIVED_RECENT.update(dir=None)
        reads.clear()
        rows = q.gpuq_jobs._archived_recent(7, NOW)
        assert len(rows) == 5
        out.append(len(reads))
    assert out[2] <= out[0] + 2, out


def test_cold_learn_reuses_the_recent_learned_file(q, monkeypatch):
    """A cold process reads learned.json instead of parsing the 30-day archive; a stale file is recomputed."""
    pol = q.gpuq_policy
    reads = []
    real = q.gpuq_jobs._read
    monkeypatch.setattr(q.gpuq_jobs, "_read", lambda p: reads.append(str(p)) or real(p))
    out = []
    for n in SIZES:
        for f in (
            list(q.paths.archive.glob("*.json")) if q.paths.archive.exists() else []
        ):
            f.unlink()
        _archive(q, n, age_days=15)
        pol._LEARNED.update(t=-1e18, peaks={}, floors={}, cold=True)
        q.gpuq_jobs._ARCHIVED.update(dir=None)
        q._write(
            q.paths.root / "learned.json",
            {"t": NOW - 30, "peaks": {"w": 7.0}, "floors": {}},
        )
        reads.clear()
        assert pol._learn(NOW)["peaks"] == {"w": 7.0}
        out.append(len(reads))
    assert max(out) <= 2, out
    pol._LEARNED.update(t=-1e18, peaks={}, floors={}, cold=True)
    q._write(
        q.paths.root / "learned.json",
        {"t": NOW - 5000, "peaks": {"w": 7.0}, "floors": {}},
    )
    assert pol._learn(NOW)["peaks"] == {}  # stale: recomputed from the jobs


def test_digest_and_report_parse_only_the_window(tmp_path, monkeypatch):
    """gpuq digest / report open archived records written inside the window, not the whole archive."""
    import json
    import os

    sys.path.insert(0, str(DEV))
    import gpuq_digest
    import gpuq_report

    now = 2_000_000_000.0
    loads = [0]
    real = json.loads
    monkeypatch.setattr(
        json,
        "loads",
        lambda *a, **k: loads.__setitem__(0, loads[0] + 1) or real(*a, **k),
    )
    digest_out, report_out = [], []
    for n in SIZES:
        root = tmp_path / f"r{n}"
        arch = root / "jobs" / "archive"
        arch.mkdir(parents=True)

        def put(name, ended):
            p = arch / f"{name}.json"
            p.write_text(
                json.dumps(
                    {
                        "id": name,
                        "label": name,
                        "state": "done",
                        "rc": 0,
                        "started": ended - 5,
                        "ended": ended,
                        "submitted": ended - 9,
                    }
                )
            )
            os.utime(p, (ended, ended))

        for i in range(n):
            put(f"old{i}", now - 20 * 86400)
        for i in range(4):
            put(f"new{i}", now - 600)
        loads[0] = 0
        res = gpuq_digest.collect(root, now - 3600, now)
        digest_out.append(loads[0])
        assert "new0" in json.dumps(res, default=str) and "old0" not in json.dumps(
            res, default=str
        )
        loads[0] = 0
        jobs = gpuq_report.load_jobs(root / "jobs", now - 3600 - 3600)
        report_out.append(loads[0])
        assert len(jobs) == 4
    assert digest_out[2] <= digest_out[0] + 2, digest_out
    assert report_out[2] <= report_out[0] + 2, report_out


def _fresh_learned(q, saved):
    pol = q.gpuq_policy
    pol._LEARNED.update(t=-1e18, peaks={}, floors={}, cold=True)
    if saved is not None:
        q._write(q.paths.root / "learned.json", saved)
    return pol._learn(NOW)


@pytest.mark.parametrize(
    "saved",
    [
        {"t": NOW + 500, "peaks": {"w": 7.0}, "floors": {}},  # from the future
        {"t": None, "peaks": {"w": 7.0}, "floors": {}},  # null t
        {"t": "x", "peaks": {"w": 7.0}, "floors": {}},  # junk t
        {"t": NOW - 5, "peaks": [1], "floors": {}},  # wrong shape
        {"t": NOW - 5, "peaks": {"w": 7.0}, "floors": None},
        [1, 2, 3],  # not a dict
    ],
)
def test_learned_file_corrupt_or_future_is_ignored(q, saved):
    assert _fresh_learned(q, saved)["peaks"] == {}


def test_learned_file_stale_when_a_job_ended_after_it(q):
    q.paths.jobs.mkdir(parents=True, exist_ok=True)
    done = {
        **_job(1, "l", "w-1", 100, state="done"),
        "started": NOW - 50,
        "ended": NOW - 10,
        "peak_gb": 90.0,
    }
    q._write(q.paths.jobs / "d.json", done)
    stale = {"t": NOW - 30, "peaks": {"zz": 1.0}, "floors": {}}
    # recomputed: the job ended after the file
    assert "zz" not in _fresh_learned(q, stale)["peaks"]
    running = {**_job(2, "l", "w-2", 100, state="running"), "overrun_gb": 99.0}
    q._write(q.paths.jobs / "r.json", running)
    q.gpuq_jobs._JOBS_CACHE.update(dir=None)
    older = {"t": NOW - 1, "peaks": {"zz": 1.0}, "floors": {}}
    # live overrun stamp: recompute
    assert "zz" not in _fresh_learned(q, {**older, "t": NOW - 1})["peaks"]


def test_learned_file_fresh_is_reused(q):
    assert _fresh_learned(q, {"t": NOW - 30, "peaks": {"w": 7.0}, "floors": {}})[
        "peaks"
    ] == {"w": 7.0}


def test_concurrent_submits_of_one_label_admit_exactly_one(q, monkeypatch, tmp_path):
    """Two submitters racing on one label: one job file, the other gets 'duplicate active label' (F3 + lock restructuring)."""
    import threading

    monkeypatch.setenv("GPUQ_NO_PREFLIGHT", "1")
    monkeypatch.setattr(q, "_ensure_daemon", lambda: None)
    monkeypatch.setattr(q, "_poke_daemon", lambda: None)
    monkeypatch.setattr(q.gpuq_preflight, "label_problems", lambda l: [])
    monkeypatch.setattr(q.gpuq_preflight, "spaced_arg_problems", lambda *a: [])
    monkeypatch.setattr(
        q.gpuq_policy, "_need_gb", lambda j: float(j.get("mem_gb") or 0)
    )
    q.paths.jobs.mkdir(parents=True, exist_ok=True)
    q.paths.logs.mkdir(parents=True, exist_ok=True)
    res, barrier = [], threading.Barrier(6)

    def go():
        barrier.wait()
        try:
            res.append(q.submit(["true"], "same-label", 1, 0, mem_gb=1.0))
        except ValueError as e:
            res.append(e)

    ts = [threading.Thread(target=go) for _ in range(6)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    ok = [r for r in res if isinstance(r, str)]
    assert len(ok) == 1, res
    assert len(list(q.paths.jobs.glob("*same-label.json"))) == 1


def test_submit_blocks_on_warm_cache_without_lock_scan(q, monkeypatch):
    """The in-lock duplicate check forces a fresh scan: a stale directory-mtime cache cannot hide a just-written job."""
    q.paths.jobs.mkdir(parents=True, exist_ok=True)
    q.gpuq_jobs._job_protos()
    c = q.gpuq_jobs._JOBS_CACHE
    # simulate a coarse-timestamp volume: a job appears without the directory key changing
    q._write(
        q.paths.jobs / "dup.json", {**_job(5, "l", "dup-label", 5, prio=0), "id": "dup"}
    )
    c["key"] = q.paths.jobs.stat().st_mtime_ns
    monkeypatch.setenv("GPUQ_NO_PREFLIGHT", "1")
    monkeypatch.setattr(q, "_ensure_daemon", lambda: None)
    monkeypatch.setattr(q, "_poke_daemon", lambda: None)
    monkeypatch.setattr(q.gpuq_preflight, "label_problems", lambda l: [])
    monkeypatch.setattr(q.gpuq_preflight, "spaced_arg_problems", lambda *a: [])
    monkeypatch.setattr(q.gpuq_policy, "_need_gb", lambda j: 1.0)
    q.paths.logs.mkdir(parents=True, exist_ok=True)
    with pytest.raises(ValueError, match="duplicate"):
        q.submit(["true"], "dup-label", 1, 0, mem_gb=1.0)


def test_a_finished_record_is_held_without_its_samples(q):
    """B-539: the CPU samples alone were 56 KB a record; the file on disk keeps them."""
    heavy = {
        "cpu_samples": [{"x": 1}],
        "memory_processes": {"1": {}},
        "env": {"GPUQ_OWNER": "o", "PATH": "p"},
    }
    q.paths.jobs.mkdir(parents=True, exist_ok=True)
    for jid, state in (("done-1", "done"), ("run-1", "running")):
        (q.paths.jobs / f"{jid}.json").write_text(
            json.dumps({"id": jid, "state": state, "submitted": 1.0, **heavy})
        )
    q.gpuq_jobs._JOBS_CACHE.update(dir=None, key=None, t=0.0, files={})
    got = {j["id"]: j for j in q.gpuq_jobs._jobs()}
    assert (
        "cpu_samples" not in got["done-1"] and "memory_processes" not in got["done-1"]
    )
    assert got["done-1"]["env"] == {"GPUQ_OWNER": "o"}
    assert got["run-1"]["cpu_samples"] and got["run-1"]["env"]["PATH"] == "p"
    assert "cpu_samples" in (q.paths.jobs / "done-1.json").read_text()
