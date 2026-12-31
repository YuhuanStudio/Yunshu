"""The record of a job: a requeued copy is the same job, a cancel is never lost, an output of an earlier run is not this job's result."""

import importlib
import json
import os
import sys
import time
from pathlib import Path

import pytest

DEV = Path(__file__).resolve().parents[2] / "scripts" / "dev"


@pytest.fixture
def q(tmp_path, monkeypatch):
    monkeypatch.setenv("GPUQ_DIR", str(tmp_path / "q"))
    sys.path.insert(0, str(DEV))
    import gpuq as module

    module = importlib.reload(module)
    for d in (module.paths.jobs, module.paths.logs):
        d.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(module, "_ensure_daemon", lambda: None)
    return module


def path_of(q, jid):
    return q.paths.jobs / f"{jid}.json"


def read(q, jid):
    return json.loads(path_of(q, jid).read_text())


def test_a_requeued_copy_is_the_same_job(q):
    jid = q.submit(
        ["true"],
        "ab-x",
        5,
        -1,
        mem_gb=20,
        gate=True,
        short=True,
        workload="Big-27B",
        outputs=["/tmp/x.json"],
        quiet=True,
    )
    raw = read(q, jid)
    assert set(raw) == set(q.JOB_SPEC) & set(raw) | set(q.RUN_STATE), (
        "submit writes a key that is in neither list"
    )
    copy = read(q, q._requeue(dict(raw), path_of(q, jid)))
    assert {k: copy.get(k) for k in raw if k in q.JOB_SPEC} == {
        k: raw[k] for k in raw if k in q.JOB_SPEC
    }
    assert copy["requeue_of"] == jid and copy["state"] == "pending"


def test_submit_declared_output_is_not_refused_as_a_missing_input(q, tmp_path):
    output = tmp_path / "future" / "now.json"
    jid = q.submit(
        [sys.executable, "-c", "pass", "--result", str(output)],
        "new-result",
        5,
        -3,
        outputs=[str(output)],
    )
    assert read(q, jid)["outputs"] == [str(output)]
    assert not output.exists()


def test_a_job_that_hangs_gets_one_raise(q):
    pf = q.gpuq_preflight
    now, history, limits = 1_000_000.0, [], []
    for n in range(6):
        limit, note = pf.learned_timeout("wide-hang-probe", 20 * 60, history, now)
        limits.append(limit / 60)
        history.append(
            {
                "id": f"j{n}",
                "label": "wide-hang-probe",
                "state": "timeout",
                "started": now - limit,
                "ended": now,
                "timeout_note": note,
            }
        )
    assert limits == [20, 40, 40, 40, 40, 40]
    assert "once" in history[1]["timeout_note"]


def start(q, jid, monkeypatch):
    """Run a queued job the way the daemon does, in this process."""
    monkeypatch.setattr(q, "POLL_S", 0.1)
    job = read(q, jid)
    assert q.gpuq_policy._claim(job, "m5")
    q._run_one(job, path_of(q, jid))
    return read(q, jid)


def test_a_cancel_in_the_first_moment_ends_the_job(q, monkeypatch):
    jid = q.submit(["/bin/sleep", "20"], "slow", 5, 0, mem_gb=0)
    monkeypatch.setattr(
        q, "_output_snapshot", lambda job: q._patch_job(path_of(q, jid), cancel=True)
    )

    def never_launch(*args, **kwargs):
        pytest.fail("a job cancelled before launch must not start a process")

    monkeypatch.setattr(q.subprocess, "Popen", never_launch)
    began = time.time()
    done = start(q, jid, monkeypatch)
    assert done["state"] == "cancelled" and time.time() - began < 15


def test_a_cancelled_job_is_not_claimed(q):
    jid = q.submit(["true"], "x", 5, 0, mem_gb=0)
    seen = read(q, jid)  # what the daemon read before the cancel
    q._patch_job(path_of(q, jid), cancel=True)
    assert not q.gpuq_policy._claim(seen, "m5")
    assert read(q, jid)["cancel"] is True and read(q, jid)["state"] == "pending"


def test_an_output_of_an_earlier_run_is_not_this_jobs_result(
    q, monkeypatch, tmp_path, capsys
):
    old = tmp_path / "r.jsonl"
    old.write_text('{"complete": true}\n')
    out = {"outputs": [str(old)], "expect_complete": True}
    idle = q.submit(["true"], "idle", 5, 0, mem_gb=0, **out)
    start(q, idle, monkeypatch)
    assert q.wait([idle]) == 1
    assert "not written by this job" in capsys.readouterr().out

    write = f"echo '{{\"complete\": true}}' > {old}"
    good = q.submit(["/bin/sh", "-c", write], "good", 5, 0, mem_gb=0, **out)
    start(q, good, monkeypatch)
    assert q.wait([good]) == 0

    resumed = q.submit(["true", "--skip-done"], "resumed", 5, 0, mem_gb=0, **out)
    start(q, resumed, monkeypatch)
    assert q.wait([resumed]) == 0


def sibling(q, jid, label, cmd, **kw):
    q._write(
        path_of(q, jid),
        {
            "id": jid,
            "label": label,
            "cmd": cmd,
            "cwd": "/w",
            "state": "pending",
            "submitted": 100.0,
            "priority": 0,
            **kw,
        },
    )


def test_only_repetitions_of_a_failed_job_are_cancelled(q):
    curve = lambda n: ["py", "curve.py", "--ctx", str(n), "--out", f"o-{n}.json"]  # noqa: E731
    for n in (20, 80, 160):
        sibling(q, f"c{n}", f"s38-curve-{n}", curve(n))
    failed = {"id": "c40", "label": "s38-curve-40", "cmd": curve(40), "cwd": "/w", "state": "failed", "submitted": 100.0}  # fmt: skip
    assert q._cancel_siblings(failed) == []
    # the same command under a counter, differing in its output and its label only
    rep = lambda n: ["py", "x.py", "--name", f"ab-probe-{n}", "--out", f"o-{n}.json"]  # noqa: E731
    sibling(q, "p2", "ab-probe-2", rep(2))
    failed = {**failed, "id": "p1", "label": "ab-probe-1", "cmd": rep(1)}
    assert q._cancel_siblings(failed) == ["p2"]


def test_a_record_without_a_submit_time_breaks_nothing(q):
    path_of(q, "half").write_text('{"label": "half"}')
    assert q.submit(["true"], "next", 5, 0, mem_gb=0)
    assert {j["id"]: j["state"] for j in q._jobs()}["half"] == "lost"


def test_the_quarantine_is_shown(q, capsys):
    (q.paths.root / "m3-quarantine.json").write_text('{"job": "a7", "error": "ssh"}')
    q.gpuq_views.status()
    assert "QUARANTINED since job a7 (ssh)" in capsys.readouterr().out
    sibling(q, "m", "m", ["true"], device="m3")
    assert q.wait(["m"], 0) == 2
    assert "QUARANTINED" in capsys.readouterr().err


def test_an_adopted_job_ends_like_any_other(q, monkeypatch):
    monkeypatch.setattr(q, "POLL_S", 0.1)
    jid = q.submit(["true"], "adopted", 5, 0, mem_gb=0)
    pid = os.spawnv(os.P_NOWAIT, "/usr/bin/true", ["true"])
    began = q.proc_start(pid)
    os.waitpid(pid, 0)
    q._patch_job(
        path_of(q, jid),
        state="running",
        pid=pid,
        pid_start=began or 1.0,
        started=time.time(),
    )
    (q.paths.logs / f"{jid}.rc").write_text("0\n")
    (q.paths.logs / f"{jid}.log").write_text("12 passed in 3s\n")
    left = q.paths.tmps / jid
    left.mkdir(parents=True)
    q._adopt(read(q, jid), path_of(q, jid))
    done = read(q, jid)
    assert done["state"] == "done" and done["summary"] and not left.exists()


def test_stall_zero_is_off_on_the_laptop_lane(q, tmp_path):
    from types import SimpleNamespace

    import gpuq_remote

    jid = q.submit(["true"], "quiet", 5, 0, mem_gb=0)
    remote = gpuq_remote.Remote.__new__(gpuq_remote.Remote)
    with open(tmp_path / "log", "w") as log:
        remote.log, remote.path = log, path_of(q, jid)
        remote.job = {**read(q, jid), "stall_s": 0}
        remote.api = SimpleNamespace(_read=q._read, _write=q._write)
        remote.size, remote.reason = 0, None
        remote.last_growth, remote.deadline = time.monotonic(), time.monotonic() + 60
        remote.call(["/bin/sleep", "0.5"])
    assert remote.reason is None


def test_wait_starts_a_daemon_when_none_runs(q, monkeypatch):
    sibling(q, "p", "p", ["true"])
    started = []
    monkeypatch.setattr(q, "_ensure_daemon", lambda: started.append(1))
    monkeypatch.setattr(q.gpuq_views, "POLL_S", 0.01)
    q._served["started"] = -1e18
    assert q.wait(["p"], 0.2, tend=q._keep_served) == 2
    assert started == [1]  # once, not at every poll
