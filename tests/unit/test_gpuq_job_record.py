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
