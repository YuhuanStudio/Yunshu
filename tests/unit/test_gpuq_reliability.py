"""Queue CLI contracts use an isolated queue; never touch the live daemon."""

import contextlib
import importlib.util
import os
import shutil
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

DEV = Path(__file__).resolve().parents[2] / "scripts/dev"


@pytest.fixture
def q(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "gpuq_reliability_test", DEV / "gpuq.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.gpuq_overrun, "budget_gb", lambda r: 1e9)  # the host's RAM must not decide a test
    # A private clock: patching sleep/monotonic on the shared time module would also patch other threads.
    module.time = types.SimpleNamespace(**vars(time))
    monkeypatch.setattr(module.gpuq_views, "time", types.SimpleNamespace(**vars(time)))
    for name, path in (
        ("ROOT", tmp_path),
        ("JOBS", tmp_path / "jobs"),
        ("LOGS", tmp_path / "logs"),
    ):
        monkeypatch.setattr(module.paths, name.lower(), path)
        path.mkdir(exist_ok=True)
    monkeypatch.setattr(module, "_ensure_daemon", lambda: None)
    return module


def job(q, jid, **kw):
    data = {
        "id": jid,
        "label": jid,
        "state": "done",
        "rc": 0,
        "submitted": 1,
        "cwd": str(q.paths.root),
        "cmd": ["true"],
        **kw,
    }
    q._write(q.paths.jobs / (jid + ".json"), data)
    return data


def test_duplicate_active_label_refused_and_prior_outputs_preserved(q):
    output = q.paths.root / "old.jsonl"
    output.write_text("original complete\n")
    first = q.submit(["true"], "reuse", 1, 0)
    before = {p: p.read_bytes() for p in q.paths.root.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="active label"):
        q.submit(["true"], "reuse", 1, 0)
    assert all(p.read_bytes() == content for p, content in before.items())
    q._patch_job(q.paths.jobs / (first + ".json"), state="done", rc=0)
    second = q.submit(["true"], "reuse", 1, 0)
    assert first != second and output.read_text() == "original complete\n"
    assert (q.paths.jobs / (first + ".json")).exists()


def test_submit_declares_outputs_and_complete(q, monkeypatch, capsys):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gpuq",
            "submit",
            "--label",
            "declared",
            "--out",
            "a",
            "--out",
            "b",
            "--expect-complete",
            "--",
            "true",
        ],
    )
    assert q.main() == 0
    jid = capsys.readouterr().out.strip()
    data = q._read(q.paths.jobs / (jid + ".json"))
    assert data["outputs"] == [str(Path.cwd() / "a"), str(Path.cwd() / "b")]
    assert data["expect_complete"] is True


def test_bounded_wait_checks_all_ids_and_prints_summary(q, capsys):
    job(q, "pending", state="pending", rc=None)
    job(q, "ok")
    assert q.wait(["pending", "ok"], max_seconds=0) == 2
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2
    assert "pending: pending rc=None" in lines[0] and "missing_outputs=" in lines[0]
    assert "ok: done rc=0" in lines[1]
    job(q, "pending")
    assert q.wait(["pending", "ok"], max_seconds=0) == 0
    job(q, "ok", state="failed", rc=7)
    assert q.wait(["pending", "ok"], max_seconds=0) == 1
    assert q.wait(["unknown"], max_seconds=0) == 1


@pytest.mark.parametrize(
    "content,expect_complete,expected",
    [
        (None, False, 1),
        ("", False, 1),
        ("partial\n", True, 1),
        ("partial\ncomplete\n", True, 0),
        ("partial\n", False, 0),
    ],
)
def test_wait_verifies_output_contract(q, content, expect_complete, expected, capsys):
    path = q.paths.root / "result"
    if content is not None:
        path.write_text(content)
    job(q, "result", outputs=[str(path)], expect_complete=expect_complete)
    assert q.wait(["result"], max_seconds=0) == expected
    text = capsys.readouterr().out
    assert "missing_outputs=" in text
    if expected:
        assert str(path) in text


def test_wait_cli_max_seconds(q, monkeypatch, capsys):
    job(q, "pending", state="pending")
    monkeypatch.setattr(sys, "argv", ["gpuq", "wait", "--max-seconds", "0", "pending"])
    assert q.main() == 2
    assert "pending: pending" in capsys.readouterr().out


@pytest.mark.parametrize(
    "waiting,reason",
    [("mem", "memory admission"), ("idle", "serving"), ("pause", "pause")],
)
def test_idle_status_explains_pending_blocker(q, waiting, reason, monkeypatch, capsys):
    job(q, "pending", state="pending", waiting=waiting)
    monkeypatch.setattr(q, "_daemon_running", lambda: True)
    q.status()
    assert "idle:" in capsys.readouterr().out
    q.status()
    assert reason in capsys.readouterr().out


def test_gpuq_scripts_byte_compile_with_python39(tmp_path):
    candidates = [shutil.which("python3.9"), "/usr/bin/python3"]
    interpreter = next(
        (
            p
            for p in candidates
            if p
            and subprocess.run(
                [p, "-c", "import sys; sys.exit(sys.version_info[:2] != (3, 9))"],
                capture_output=True,
            ).returncode
            == 0
        ),
        None,
    )
    if interpreter is None:
        pytest.skip("Python 3.9 is unavailable")
    script = "import py_compile, sys; [py_compile.compile(p, doraise=True) for p in sys.argv[1:]]"
    subprocess.run(
        [interpreter, "-c", script, *map(str, DEV.glob("gpuq*.py"))],
        env={**os.environ, "PYTHONPYCACHEPREFIX": str(tmp_path)},
        check=True,
    )


def test_concurrent_submit_serializes_label_admission(q):
    from concurrent.futures import ThreadPoolExecutor

    def submit():
        try:
            return q.submit(["true"], "shared", 1, 0)
        except ValueError:
            return None

    with ThreadPoolExecutor(max_workers=4) as pool:
        ids = list(pool.map(lambda _: submit(), range(4)))
    assert sum(jid is not None for jid in ids) == 1
    assert len(q._jobs()) == 1


def test_wait_deadline_is_global_and_sleep_is_bounded(q, monkeypatch, capsys):
    job(q, "first", state="pending")
    job(q, "second", state="running")
    elapsed = [0.0]
    sleeps = []
    monkeypatch.setattr(q.gpuq_views.time, "monotonic", lambda: elapsed[0])

    def sleep(seconds):
        sleeps.append(seconds)
        elapsed[0] += seconds

    monkeypatch.setattr(q.gpuq_views.time, "sleep", sleep)
    assert q.wait(["first", "second"], max_seconds=0.1) == 2
    assert sleeps == [0.1]
    assert len(capsys.readouterr().out.splitlines()) == 2


def test_clock_patches_stay_inside_the_module(q, monkeypatch):
    # Under xdist a leftover thread calling time.sleep spun on the patched clock and flooded `sleeps`.
    real_sleep = time.sleep
    monkeypatch.setattr(q.time, "sleep", lambda seconds: None)
    assert time.sleep is real_sleep


def test_label_reuse_preserves_all_previous_job_artifacts(q):
    first = q.submit(["true"], "reuse-files", 1, 0)
    for suffix in ("log", "rc", "pauses.json"):
        (q.paths.logs / (first + "." + suffix)).write_text("original " + suffix)
    q._patch_job(q.paths.jobs / (first + ".json"), state="done", rc=0)
    snapshot = {
        p: p.read_bytes()
        for p in [q.paths.jobs / (first + ".json"), *q.paths.logs.iterdir()]
    }
    q.submit(["true"], "reuse-files", 1, 0)
    assert all(p.read_bytes() == content for p, content in snapshot.items())


def test_starved_backlog_job_ages_one_step(q, monkeypatch):
    now = 100_000.0
    monkeypatch.setattr(q.clock, "now", lambda: now)
    old = dict(
        id="old",
        state="pending",
        priority=-1,
        submitted=now - q.gpuq_policy.AGE_S - 1,
        env={},
    )
    deep = dict(
        id="deep",
        state="pending",
        priority=-3,
        submitted=now - 3 * q.gpuq_policy.AGE_S,
        env={},
    )
    fresh = dict(id="fresh", state="pending", priority=0, submitted=now - 5, env={})
    # p-1 that waited AGE_S competes with p0 (older first); deep backlog only rises one step.
    assert q._eff_priority(old, now) == 0
    assert q._eff_priority(deep, now) == -2
    assert q._pick([old, deep, fresh])["id"] == "old"
    young = dict(old, id="young", submitted=now - 60)
    assert q._pick([young, fresh])["id"] == "fresh"


def test_aged_backlog_job_does_not_preempt_running_backlog(q):
    now = 100_000.0
    aged = dict(
        id="aged",
        state="pending",
        priority=-1,
        submitted=now - q.gpuq_policy.AGE_S - 1,
        env={},
    )
    interactive = dict(id="p0", state="pending", priority=0, submitted=now, env={})
    assert q._eff_priority(aged, now) == 0
    assert [j["id"] for j in q._preempting([aged, interactive])] == ["p0"]


def test_aged_running_backlog_job_is_not_preempted(q, monkeypatch):
    now = 100_000.0
    monkeypatch.setattr(q.clock, "now", lambda: now)
    aged = dict(
        id="aged",
        state="running",
        priority=-1,
        submitted=now - q.gpuq_policy.AGE_S - 1,
        started=now - 60,
        pid=1,
        env={},
    )
    fresh = dict(
        id="fresh", state="running", priority=-1, submitted=now - 60, pid=2, env={}
    )
    assert q._eff_priority(aged, now) == 0
    assert q._eff_priority(fresh, now) == -1
    q._write(q.paths.jobs / "aged.json", aged)
    q.submit(["true"], "interactive", 1, 0)
    pauser = q.Pauser(aged, q.paths.jobs / "aged.json")
    monkeypatch.setattr(pauser, "_signal", lambda sig: None)
    assert q._priority_step(pauser, q.ServingGate(), now) is False
    assert not pauser.paused


def test_priority_caps_demote_secondary_labels(q):
    (q.paths.root / "priority_caps.json").write_text('{"bigmoe-": -2, "mm-": -9}')
    t0 = time.time() - 60  # young: a job past STARVE_S would earn a starvation admission
    job(q, "a", label="bigmoe-quality", state="pending", priority=0, submitted=t0 + 1)
    job(q, "b", label="wide4-timing", state="pending", priority=0, submitted=t0 + 2)
    job(q, "c", label="mm-smoke", state="pending", priority=-9, submitted=t0 + 3)
    jobs = {j["id"]: j for j in q._jobs()}
    assert jobs["a"]["priority"] == -2 and jobs["a"]["priority_requested"] == 0
    assert jobs["b"]["priority"] == 0 and "priority_requested" not in jobs["b"]
    assert jobs["c"]["priority"] == -9 and "priority_requested" not in jobs["c"]
    assert q._pick(q._jobs())["id"] == "b"


def test_missing_priority_caps_change_nothing(q):
    job(q, "a", label="bigmoe-quality", state="pending", priority=0)
    assert q._jobs()[0]["priority"] == 0


def test_aged_running_backlog_job_yields_after_its_slice(q, monkeypatch):
    monkeypatch.setattr(q.gpuq_policy, "free_memory_gb", lambda: 100.0)
    now = 100_000.0
    monkeypatch.setattr(q.clock, "now", lambda: now)
    aged = dict(
        id="aged",
        state="running",
        priority=-1,
        submitted=now - q.gpuq_policy.AGE_S - 1,
        started=now - q.AGED_SLICE_S - 1,
        pid=1,
        env={},
    )
    q._write(q.paths.jobs / "aged.json", aged)
    q.submit(["true"], "interactive", 1, 0)
    pauser = q.Pauser(aged, q.paths.jobs / "aged.json")
    monkeypatch.setattr(pauser, "_signal", lambda sig: None)
    monkeypatch.setattr(q, "_execute", lambda *a, **k: None)
    q._priority_step(pauser, q.ServingGate(), now)
    assert pauser.paused
    # A resume restarts the slice.
    aged2 = dict(aged, id="aged2", pauses=[[now - 600, now - 60]])
    q._write(q.paths.jobs / "aged2.json", aged2)
    pauser2 = q.Pauser(aged2, q.paths.jobs / "aged2.json")
    monkeypatch.setattr(pauser2, "_signal", lambda sig: None)
    assert q._priority_step(pauser2, q.ServingGate(), now) is False
    assert not pauser2.paused


def test_short_checks_run_first_within_a_priority(q):
    import time

    now = time.time()
    big = dict(
        id="big",
        label="wide5-matrix-r3",
        state="pending",
        priority=0,
        submitted=now - 9,
        env={},
    )
    tiny = dict(
        id="tiny",
        label="prefill5-identity-tiny-1933",
        state="pending",
        priority=0,
        submitted=now,
        env={},
    )
    low = dict(
        id="low",
        label="audit-smoke-x",
        state="pending",
        priority=-1,
        submitted=now - 10,
        env={},
    )
    assert q._pick([big, tiny, low])["id"] == "tiny"
    assert q._pick([big, low])["id"] == "big"
    assert not q.gpuq_jobs._is_short(
        dict(label="tinyllama-bench")
    ) and q.gpuq_jobs._is_short(dict(label="x-smoke"))


def test_running_p0_job_is_never_paused_for_priority(q, monkeypatch):
    now = 100_000.0
    monkeypatch.setattr(q.clock, "now", lambda: now)
    job = dict(
        id="p0",
        state="running",
        priority=0,
        submitted=now - 3 * q.gpuq_policy.AGE_S,
        started=now - 3 * q.AGED_SLICE_S,
        pid=1,
        env={},
    )
    q._write(q.paths.jobs / "p0.json", job)
    q.submit(["true"], "x-smoke", 1, 0)
    pauser = q.Pauser(job, q.paths.jobs / "p0.json")
    monkeypatch.setattr(pauser, "_signal", lambda sig: None)
    monkeypatch.setattr(q, "_execute", lambda *a, **k: None)
    assert q._priority_step(pauser, q.ServingGate(), now) is False
    assert not pauser.paused


def test_exited_jobs_are_adopted_before_live_ones(q, monkeypatch):
    monkeypatch.setattr(q, "_alive", lambda pid: pid == 1)
    jobs = [
        dict(id="live", state="running", pid=1),
        dict(id="gone", state="running", pid=2),
        dict(id="queued", state="pending"),
    ]
    assert [j["id"] for j in q._adoption_order(jobs)] == ["gone", "live"]


def test_aging_never_lifts_a_capped_job_over_its_cap(q, monkeypatch):
    now = 100_000.0
    monkeypatch.setattr(q.clock, "now", lambda: now)
    (q.paths.root / "priority_caps.json").write_text('{"research-": -1}')
    job(
        q,
        "r",
        label="research-timing",
        state="pending",
        priority=0,
        submitted=now - 3 * q.gpuq_policy.AGE_S,
    )
    job(q, "core", label="core-timing", state="pending", priority=0, submitted=now - 5)
    jobs = {j["id"]: j for j in q._jobs()}
    assert q._eff_priority(jobs["r"], now) == -1
    assert q._pick(q._jobs())["id"] == "core"


def test_memory_starved_p0_job_stops_preemption(q, monkeypatch):
    # A paused backlog job stays resident; a large p0 job cannot fit beside it.
    # After MEM_RESERVE_S the backlog job resumes instead of yielding to smaller
    # p0 jobs, so it finishes and the large job can run.
    monkeypatch.setattr(q.gpuq_policy, "free_memory_gb", lambda: 50.0)
    now = 100_000.0
    monkeypatch.setattr(q.clock, "now", lambda: now)
    # Requeues exhausted: the reservation is the fallback.
    low = dict(
        id="low",
        state="running",
        priority=-1,
        submitted=now - 60,
        started=now - 60,
        pid=1,
        env={},
        requeues=q.MAX_REQUEUES,
    )
    q._write(q.paths.jobs / "low.json", low)
    q.submit(["true"], "big-128k", 1, 0, mem_gb=80.0)
    q.submit(["true"], "small", 1, 0, mem_gb=10.0)
    ran = []
    monkeypatch.setattr(q, "_execute", lambda job, *a, **k: ran.append(job["label"]))
    pauser = q.Pauser(low, q.paths.jobs / "low.json")
    monkeypatch.setattr(pauser, "_signal", lambda sig: None)
    assert q._priority_step(pauser, q.ServingGate(), now) is True
    assert ran == ["small"]
    # The small job finished; another arrives after the big one starved long enough.
    later = now + q.MEM_RESERVE_S + 1
    monkeypatch.setattr(q.clock, "now", lambda: later)
    for j in q._jobs():
        if j.get("label") == "small":
            q._patch_job(q.paths.jobs / f"{j['id']}.json", state="done", ended=later)
    q.submit(["true"], "small2", 1, 0, mem_gb=10.0)
    assert q._priority_step(pauser, q.ServingGate(), later) is False
    assert ran == ["small"]


def test_research_job_is_requeued_when_p0_work_does_not_fit(q, monkeypatch):
    (q.paths.root / "priority_caps.json").write_text('{"rapidmlx-": -1}')
    monkeypatch.setattr(q.gpuq_policy, "free_memory_gb", lambda: 50.0)
    now = 100_000.0
    monkeypatch.setattr(q.clock, "now", lambda: now)
    low = dict(
        id="low",
        label="rapidmlx-matrix",
        state="running",
        priority=-1,
        submitted=now - 600,
        started=now - 500,
        pid=1,
        env={},
        cmd=["true"],
        cwd=str(q.paths.root),
        mem_gb=24.0,
    )
    q._write(q.paths.jobs / "low.json", low)
    q.submit(["true"], "big-128k", 1, 0, mem_gb=80.0)
    q.submit(["true"], "small", 1, 0, mem_gb=10.0)
    ran = []
    monkeypatch.setattr(q, "_execute", lambda job, *a, **k: ran.append(job["label"]))
    pauser = q.Pauser(low, q.paths.jobs / "low.json")
    monkeypatch.setattr(pauser, "_signal", lambda sig: None)
    assert q._priority_step(pauser, q.ServingGate(), now) is False
    assert ran == []
    stopped = q._read(q.paths.jobs / "low.json")
    assert stopped["cancel"] is True and low["requeued_as"] == stopped["requeued_as"]
    clone = q._read(q.paths.jobs / f"{stopped['requeued_as']}.json")
    assert clone["state"] == "pending" and clone["label"] == "rapidmlx-matrix"
    assert clone["cmd"] == ["true"] and clone["priority"] == -1
    assert clone["submitted"] == now - 600 and clone["requeues"] == 1
    # Only once per run: the next poll goes through the cancel path, not here.
    assert q._priority_step(pauser, q.ServingGate(), now) is False
    assert len([j for j in q._jobs() if j.get("label") == "rapidmlx-matrix"]) == 2


def test_memory_need_learns_from_recent_peaks_of_the_same_workload(q, monkeypatch):
    now = 500_000.0
    monkeypatch.setattr(q.clock, "now", lambda: now)
    q.gpuq_policy._LEARNED.update(t=-1e18)  # another test file may have filled the shared cache
    job(q, "a", label="wide7-probe-1", ended=now - 3600, peak_gb=49.0)
    job(
        q,
        "b",
        label="wide7-old-2",
        ended=now - q.gpuq_policy.KEY_PEAK_WINDOW_S - 1,
        peak_gb=90.0,
    )
    job(q, "c", label="prefill6-x", ended=now - 60, peak_gb=70.0)
    assert q.gpuq_policy._need_gb(dict(label="wide7-probe-3", mem_gb=24.0)) == 49.0
    assert q.gpuq_policy._need_gb(dict(label="wide7-probe-3", mem_gb=60.0)) == 60.0
    assert q.gpuq_policy._need_gb(dict(label="lab-tiny", mem_gb=24.0)) == 24.0
    assert q.gpuq_policy._need_gb(dict(label="wide7-cpu", mem_gb=0.0)) == 0.0


def test_peak_footprint_is_recorded(q, monkeypatch):
    j = job(q, "r", state="running")
    path = q.paths.jobs / "r.json"
    readings = iter([12.0, 30.0, 20.0])
    monkeypatch.setattr(q, "_footprint_gb", lambda pid: next(readings))
    for t in (0.0, q.PEAK_SAMPLE_S, 2 * q.PEAK_SAMPLE_S):
        q._sample_peak(j, path, 123, 1000.0 + t)
    assert q._read(path)["peak_gb"] == 30.0
    q._sample_peak(j, path, 123, 1000.0 + 2 * q.PEAK_SAMPLE_S + 1)  # rate-limited
    assert q._read(path)["peak_gb"] == 30.0


def test_stopped_backlog_job_is_requeued_when_p0_work_does_not_fit(q, monkeypatch):
    monkeypatch.setattr(q.gpuq_policy, "free_memory_gb", lambda: 50.0)
    now = 100_000.0
    monkeypatch.setattr(q.clock, "now", lambda: now)
    low = dict(
        id="low",
        label="soak-x",
        state="running",
        priority=-1,
        submitted=now - 600,
        started=now - 500,
        pid=1,
        env={},
        cmd=["true"],
        cwd=str(q.paths.root),
    )
    q._write(q.paths.jobs / "low.json", low)
    pauser = q.Pauser(low, q.paths.jobs / "low.json")
    monkeypatch.setattr(pauser, "_signal", lambda sig: None)
    pauser.pause(now - 60, reason="priority")
    q.submit(["true"], "big-128k", 1, 0, mem_gb=80.0)
    assert q._priority_step(pauser, q.ServingGate(), now) is False
    assert q._read(q.paths.jobs / "low.json")["cancel"] is True


def test_running_unlabelled_backlog_job_keeps_running_when_p0_does_not_fit(
    q, monkeypatch
):
    monkeypatch.setattr(q.gpuq_policy, "free_memory_gb", lambda: 50.0)
    now = 100_000.0
    monkeypatch.setattr(q.clock, "now", lambda: now)
    low = dict(
        id="low",
        label="soak-x",
        state="running",
        priority=-1,
        submitted=now - 600,
        started=now - 500,
        pid=1,
        env={},
        cmd=["true"],
        cwd=str(q.paths.root),
    )
    q._write(q.paths.jobs / "low.json", low)
    pauser = q.Pauser(low, q.paths.jobs / "low.json")
    monkeypatch.setattr(pauser, "_signal", lambda sig: None)
    q.submit(["true"], "big-128k", 1, 0, mem_gb=80.0)
    assert q._priority_step(pauser, q.ServingGate(), now) is False
    assert not pauser.paused and not q._read(q.paths.jobs / "low.json").get("cancel")


def test_failed_rep_cancels_its_pending_siblings(q):
    job(q, "r1", label="wide8-api-small-r1", state="pending", submitted=100)
    job(q, "r2", label="wide8-api-small-r2", state="pending", submitted=101)
    job(q, "big", label="wide8-api-big-r1", state="pending", submitted=101)
    job(q, "late", label="wide8-api-small-r9", state="pending", submitted=100 + 7200)
    failed = dict(
        id="r0", label="wide8-api-small-r0", state="failed", rc=1, submitted=99
    )
    assert sorted(q._cancel_siblings(failed)) == ["r1", "r2"]
    assert q._read(q.paths.jobs / "r1.json")["cancel"] is True
    assert "r0 failed" in q._read(q.paths.jobs / "r2.json")["cancel_reason"]
    assert not q._read(q.paths.jobs / "big.json").get("cancel")
    assert not q._read(q.paths.jobs / "late.json").get("cancel")
    assert q._cancel_siblings(dict(failed, state="timeout")) == []
    assert q._cancel_siblings(dict(failed, label="solo")) == []
    assert q._stem("prefill6-readme-http32k-r3-0800") == "prefill6-readme-http32k"


def test_stem_keeps_sizes(q):
    assert q._stem("memab-27b-r2") == "memab-27b"
    assert q._stem("wide7-api-core-pilot-10b") == "wide7-api-core-pilot-10b"


def test_external_worktrees_take_turns(q, monkeypatch):
    monkeypatch.setattr(
        q.gpuq_policy, "HOLD_MAX_S", 0
    )  # round-robin fallback (no line holding)
    import time

    now = time.time()
    w = "/Volumes/P5Plus/yunshu-build/codex/worktrees"
    assert q.gpuq_jobs._owner(dict(cwd=f"{w}/wide-lead/x", env={})) == "wide-lead"
    assert q.gpuq_jobs._owner(dict(cwd="/repo/.claude/worktrees/a/b", env={})) == "a"
    assert q.gpuq_jobs._owner(dict(cwd="/repo", env={})) == "main"
    assert (
        q.gpuq_jobs._owner(dict(cwd="/repo", label="hol-long-x", env={})) == "main:hol"
    )
    assert (
        q.gpuq_jobs._owner(dict(cwd="/repo", label="longgap-tree-y", env={}))
        == "main:longgap"
    )
    assert q.gpuq_jobs._owner(dict(cwd="/x/Yunshu-wt-hol/scripts", env={})) == "hol"
    assert q.gpuq_jobs._owner(dict(cwd="/x/Yunshu-wt-longgap", env={})) == "longgap"
    jobs = [
        dict(
            id="ran",
            label="wide8-a",
            state="done",
            priority=0,
            submitted=now - 99,
            started=now - 60,
            cwd=f"{w}/wide-lead",
            env={},
        ),
        dict(
            id="w2",
            label="wide8-b",
            state="pending",
            priority=0,
            submitted=now - 50,
            cwd=f"{w}/wide-lead",
            env={},
        ),
        dict(
            id="p1",
            label="prefill7-c",
            state="pending",
            priority=0,
            submitted=now - 10,
            cwd=f"{w}/prefill-lead",
            env={},
        ),
    ]
    # wide-lead just ran: the other line goes next even though it submitted later.
    assert q._pick(jobs)["id"] == "p1"


def test_drain_flag_needs_a_live_restarter(q):
    import os

    assert not q._draining()
    (q.paths.root / "drain").write_text(f"{os.getpid()} 1")
    assert q._draining()
    (q.paths.root / "drain").write_text("999999 1")  # restarter gone: queue keeps going
    assert not q._draining()


def test_draining_daemon_starts_no_priority_work(q, monkeypatch):
    import os

    now = 100_000.0
    monkeypatch.setattr(q.clock, "now", lambda: now)
    low = dict(
        id="low",
        state="running",
        priority=-1,
        submitted=now - 60,
        started=now - 60,
        pid=1,
        env={},
    )
    q._write(q.paths.jobs / "low.json", low)
    q.submit(["true"], "x-smoke", 1, 0)
    ran = []
    monkeypatch.setattr(q, "_execute", lambda job, *a, **k: ran.append(job["id"]))
    pauser = q.Pauser(low, q.paths.jobs / "low.json")
    monkeypatch.setattr(pauser, "_signal", lambda sig: None)
    (q.paths.root / "drain").write_text(f"{os.getpid()} 1")
    assert q._priority_step(pauser, q.ServingGate(), now) is False
    assert ran == [] and not pauser.paused


def test_stats_counts_wasted_minutes(q, capsys, monkeypatch):
    now = 100_000.0
    monkeypatch.setattr(q.clock, "now", lambda: now)
    job(q, "a", label="wide8-x", state="done", started=now - 600, ended=now - 300)
    job(q, "b", label="wide8-y", state="timeout", started=now - 1500, ended=now - 900)
    job(q, "c", label="prefill7-z", state="failed", started=now - 120, ended=now - 60)
    q.stats(24)
    out = capsys.readouterr().out
    assert "3 jobs, 16 GPU min, 11 min wasted" in out
    assert "wide8" in out and "wasted=  10.0 min" in out


def test_m3_jobs_do_not_cost_an_owner_its_m5_turn(q, monkeypatch):
    monkeypatch.setattr(
        q.gpuq_policy, "HOLD_MAX_S", 0
    )  # round-robin fallback (no line holding)
    """main's M3 sweep must not push main's M5 job behind other owners (2026-10-06)."""
    import time

    now = time.time()
    jobs = [
        dict(
            id="m3",
            label="sweep",
            state="done",
            priority=0,
            submitted=now - 90,
            started=now - 10,
            device="m3",
            cwd="/repo",
            env={},
        ),
        dict(
            id="o",
            label="other-x",
            state="done",
            priority=0,
            submitted=now - 90,
            started=now - 50,
            cwd="/x/Yunshu-wt-other",
            env={},
        ),
        dict(
            id="mine",
            label="yv-long",
            state="pending",
            priority=0,
            submitted=now - 40,
            cwd="/repo",
            env={},
        ),
        dict(
            id="theirs",
            label="other-y",
            state="pending",
            priority=0,
            submitted=now - 30,
            cwd="/x/Yunshu-wt-other",
            env={},
        ),
    ]
    assert q._pick(jobs)["id"] == "mine"


def test_quiet_timing_job_is_requeued_not_paused_for_priority_work(q, monkeypatch):
    monkeypatch.setattr(q.gpuq_policy, "free_memory_gb", lambda: 100.0)
    now = 100_000.0
    monkeypatch.setattr(q.clock, "now", lambda: now)
    low = dict(
        id="low",
        label="replykv-speed",
        state="running",
        priority=-1,
        quiet=True,
        submitted=now - 600,
        started=now - 500,
        pid=1,
        env={},
        cmd=["true"],
        cwd=str(q.paths.root),
        mem_gb=24.0,
    )
    q._write(q.paths.jobs / "low.json", low)
    q.submit(["true"], "gate-stage", 1, 0, mem_gb=10.0)
    ran = []
    monkeypatch.setattr(q, "_execute", lambda job, *a, **k: ran.append(job["label"]))
    pauser = q.Pauser(low, q.paths.jobs / "low.json")
    signals = []
    monkeypatch.setattr(pauser, "_signal", lambda sig: signals.append(sig))
    assert q._priority_step(pauser, q.ServingGate(), now) is False
    assert not pauser.paused and signals == []  # never stopped mid-measurement
    stopped = q._read(q.paths.jobs / "low.json")
    assert stopped["cancel"] is True
    clone = q._read(q.paths.jobs / f"{stopped['requeued_as']}.json")
    assert clone["state"] == "pending" and clone["quiet"] and clone["requeues"] == 1


def _backlog(q, now, **kw):
    low = dict(
        id="low",
        label="fnchain-identity",
        state="running",
        priority=-3,
        submitted=now - 600,
        started=now - 500,
        pid=1,
        env={},
        cmd=["true"],
        cwd=str(q.paths.root),
        mem_gb=24.0,
        **kw,
    )
    q._write(q.paths.jobs / "low.json", low)
    return low


def test_backlog_job_is_requeued_not_paused_under_long_work(q, monkeypatch):
    monkeypatch.setattr(q.gpuq_policy, "free_memory_gb", lambda: 100.0)
    now = 100_000.0
    monkeypatch.setattr(q.clock, "now", lambda: now)
    low = _backlog(q, now)
    q.submit(["true"], "deploy27b-soak60", 90, 0, mem_gb=10.0)  # a long p0 job
    monkeypatch.setattr(q, "_execute", lambda job, *a, **k: None)
    pauser = q.Pauser(low, q.paths.jobs / "low.json")
    signals = []
    monkeypatch.setattr(pauser, "_signal", lambda sig: signals.append(sig))
    assert q._priority_step(pauser, q.ServingGate(), now) is False
    assert not pauser.paused and signals == []
    stopped = q._read(q.paths.jobs / "low.json")
    assert stopped["cancel"] is True
    assert (
        q._read(q.paths.jobs / f"{stopped['requeued_as']}.json")["state"] == "pending"
    )


def test_backlog_job_still_pauses_under_short_work(q, monkeypatch):
    monkeypatch.setattr(q.gpuq_policy, "free_memory_gb", lambda: 100.0)
    now = 100_000.0
    monkeypatch.setattr(q.clock, "now", lambda: now)
    low = _backlog(q, now)
    q.submit(["true"], "tf110-smoke", 5, 0, mem_gb=10.0)  # short p0 job
    monkeypatch.setattr(q, "_execute", lambda job, *a, **k: None)
    pauser = q.Pauser(low, q.paths.jobs / "low.json")
    monkeypatch.setattr(pauser, "_signal", lambda sig: None)
    q._priority_step(pauser, q.ServingGate(), now)
    assert not q._read(q.paths.jobs / "low.json").get("cancel")


@pytest.mark.parametrize(
    "content,expected",
    [
        ('{"complete": false}\n', 1),
        ("run incomplete\n", 1),
        ('{"complete": "yes"}\n', 1),
        ('{"complete": true}\n', 0),
        ('{"kind": "x"}\n{"complete": true, "n": 3}\n', 0),
    ],
)
def test_expect_complete_requires_structured_true(q, content, expected):
    path = q.paths.root / "result"
    path.write_text(content)
    job(q, "result", outputs=[str(path)], expect_complete=True)
    assert q.wait(["result"], max_seconds=0) == expected


def _state(pid):
    return subprocess.check_output(
        ["ps", "-o", "stat=", "-p", str(pid)], text=True
    ).strip()


def test_pause_stops_a_server_the_job_started_in_its_own_session(q, tmp_path):
    # tfbench starts its server with start_new_session: SIGSTOP of the job's group alone
    # left that server decoding while the job was "paused" (2026-10-21, a timed cell 7x slow)
    pidfile = tmp_path / "server.pid"
    script = (
        "import subprocess, sys, time\n"
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'],"
        " start_new_session=True)\n"
        f"open({str(pidfile)!r}, 'w').write(str(p.pid))\n"
        "time.sleep(60)\n"
    )
    root = subprocess.Popen([sys.executable, "-c", script], start_new_session=True)
    try:
        for _ in range(100):
            if pidfile.exists() and pidfile.read_text():
                break
            import time

            time.sleep(0.05)
        server = int(pidfile.read_text())
        assert os.getpgid(server) != root.pid
        pauser = q.Pauser({"id": "j", "pid": root.pid}, q.paths.jobs / "j.json")
        q._write(q.paths.jobs / "j.json", {"id": "j"})
        pauser.pause(1.0)
        assert _state(root.pid).startswith("T") and _state(server).startswith("T")
        pauser.resume(2.0)
        assert not _state(server).startswith("T")
        q._signal_tree(root.pid, 9)
        root.wait(timeout=10)
        for _ in range(100):
            try:
                os.kill(server, 0)
            except ProcessLookupError:
                break
            import time

            time.sleep(0.05)
        else:
            raise AssertionError("the job's own-session server survived the kill")
    finally:
        root.kill()


def test_job_end_sweeps_a_background_child_that_ignored_sigint(q, tmp_path):
    # ci-local runs `pytest ... &` in a non-interactive sh: the background child ignores SIGINT, so a cancel
    # killed the shell and left pytest running with PPID 1 (2026-11-20: twice overlapped a Flash-Next load)
    import signal
    import time

    pidfile = tmp_path / "child.pid"
    root = subprocess.Popen(
        ["/bin/sh", "-c", f"sleep 60 & echo $! > {pidfile}; wait"],
        start_new_session=True,
        # root cause of the 2026-11-28 flake: a pytest started as a background job of a non-interactive shell inherits SIGINT as
        # ignored, so the shell never died on the cancel's SIGINT (the 10 s wait expiring). Only the shell's own disposition is reset;
        # its background child still gets the non-interactive shell's ignore, which is the case under test.
        preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL),
    )
    for _ in range(1200):
        if pidfile.exists() and pidfile.read_text().strip():
            break
        time.sleep(0.05)
    else:
        raise AssertionError("the shell never wrote the background child's pid")
    child = int(pidfile.read_text())
    try:
        os.killpg(root.pid, signal.SIGINT)  # what a cancel sends
        root.wait(timeout=60)
        os.kill(child, 0)  # the background child survived the SIGINT: the bug
        assert child in q._sweep_group(root.pid, grace_s=30)
        for _ in range(1200):
            try:
                os.kill(child, 0)
            except ProcessLookupError:
                break
            time.sleep(0.05)
        else:
            raise AssertionError("the job's background child survived the sweep")
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.kill(child, 9)


def test_sweep_group_never_signals_the_daemons_own_group(q):
    assert q._sweep_group(os.getpgid(0)) == []
    assert q._sweep_group(1) == []


def test_a_requeued_verify_session_resumes_instead_of_restarting(q):
    """gpuq stopped 9 p-1 `yunshu_verify session` jobs 20-38 min in (196 GPU-min in 7 days); the copy re-ran every cell from zero."""
    session = ["env", "PYTHONPATH=/x", "/v/bin/python3", "-m", "yunshu_verify", "session", "--model", "m", "--events", "/e.jsonl"]
    low = job(q, "low", state="running", priority=-1, cmd=session)
    plain = job(q, "plain", state="running", priority=-1, cmd=["python", "scripts/research/probe.py", "a"])
    clone = q._read(q.paths.jobs / f"{q._requeue(low, q.paths.jobs / 'low.json')}.json")
    assert clone["cmd"] == [*session, "--skip-done"]
    other = q._read(q.paths.jobs / f"{q._requeue(plain, q.paths.jobs / 'plain.json')}.json")
    assert other["cmd"] == ["python", "scripts/research/probe.py", "a"]  # only a verify session knows --skip-done
    again = job(q, "again", state="running", priority=-1, cmd=[*session, "--skip-done"])
    assert q._read(q.paths.jobs / f"{q._requeue(again, q.paths.jobs / 'again.json')}.json")["cmd"].count("--skip-done") == 1
