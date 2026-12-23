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
    began = time.time()
    done = start(q, jid, monkeypatch)
    assert done["state"] == "cancelled" and time.time() - began < 15


def test_a_cancelled_job_is_not_claimed(q):
    jid = q.submit(["true"], "x", 5, 0, mem_gb=0)
    seen = read(q, jid)  # what the daemon read before the cancel
    q._patch_job(path_of(q, jid), cancel=True)
    assert not q.gpuq_policy._claim(seen, "m5")
    assert read(q, jid)["cancel"] is True and read(q, jid)["state"] == "pending"
