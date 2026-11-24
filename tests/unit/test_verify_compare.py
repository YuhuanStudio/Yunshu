"""yunshu-verify compare: the fail-closed judgement of one fullcmp batch, the recording, and the driver's --inline mode.

No GPU, no competitors, no real queue: the gpuq client and the driver's audit are fakes; the inline tests run
tiny shell bodies in place of the cell jobs.
"""

import importlib.util
import json
import sqlite3
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.support.harness_path import harness_path, use_harness

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / "python"))
use_harness()
from yunshu_verify import compare  # noqa: E402

_SPEC = importlib.util.spec_from_file_location(
    "fullcmp_run_inline_t", harness_path() / "fullcmp_run.py"
)
drv = importlib.util.module_from_spec(_SPEC)
sys.modules["fullcmp_run_inline_t"] = drv
_SPEC.loader.exec_module(drv)

DONE_LOG = "B1: 3 jobs done, audit clean\n"
EXPECTED = [("eng", "c1", 0), ("eng", "c1", 1)]


def _judge(**over):
    kw = dict(
        state="done",
        rc=0,
        log=DONE_LOG,
        expected=list(EXPECTED),
        complete=lambda e, c, r: True,
        audit_rc=lambda: 0,
    )
    kw.update(over)
    return compare.judge("B1", **kw)


def test_judge_pass_when_job_records_and_audit_hold():
    status, reasons = _judge()
    assert status == "PASS", reasons


def test_judge_fail_on_missing_record_and_audit_not_consulted():
    calls = []

    def audit():
        calls.append(1)
        return 0

    status, reasons = _judge(
        complete=lambda e, c, r: (c, r) != ("c1", 1), audit_rc=audit
    )
    assert status == "FAIL"
    assert any("missing record: eng/c1 r1" in r for r in reasons)
    assert calls == []  # a missing record is judged before the audit runs


def test_judge_fail_on_audit_violation():
    status, reasons = _judge(audit_rc=lambda: 1)
    assert status == "FAIL" and "fullcmp_audit exit 1" in reasons[0]


@pytest.mark.parametrize(
    "over",
    [
        {
            "rc": 1,
            "state": "done",
        },  # driver exited nonzero (failed job, audit violation, refused)
        {"rc": 0, "state": "failed"},  # gpuq says the job failed
        {"rc": None, "state": "timeout"},  # the job ran out of its time
        {"log": "B1: 3 jobs done\n"},  # no completion line
        {
            "log": "B2: 3 jobs done, audit clean\n"
        },  # another batch's line does not count
        {"expected": []},  # an empty expectation is not a pass
    ],
)
def test_judge_infra_when_run_did_not_finish_cleanly(over):
    status, _ = _judge(**over)
    assert status == "INFRA"


def test_expected_records_follow_the_audit_rep_rule():
    manifest = {
        "cells": [
            {"engine": "a", "cell": "x", "reps": 2},
            {"engine": "b", "cell": "y", "reps": 2, "need_rep3": True},
        ]
    }
    fa = SimpleNamespace(
        expected_reps=lambda cell, m: 3 if cell.get("need_rep3") else cell["reps"]
    )
    assert compare.expected_records(manifest, fa) == [
        ("a", "x", 0),
        ("a", "x", 1),
        ("b", "y", 0),
        ("b", "y", 1),
        ("b", "y", 2),
    ]


class FakeQueue:
    def __init__(self, state="done", rc=0, log=DONE_LOG):
        self.state, self.rc, self.log = state, rc, log
        self.submitted = []

    def submit(self, label, argv, **kw):
        self.submitted.append((label, argv, kw))
        return "1-000001-" + label

    def wait(self, jid):
        return SimpleNamespace(id=jid, state=self.state, rc=self.rc)

    def log_text(self, jid):
        return self.log


def _fake_driver(tmp_path, complete_set):
    manifest = tmp_path / "m.jsonl"
    manifest.write_text("")
    audit_dir = tmp_path / "audit"
    audit_dir.mkdir()
    (audit_dir / "B1_audit_manifest.json").write_text(
        '{"reps": 2, "cells": [{"engine": "eng", "cell": "c1"}]}'
    )
    return SimpleNamespace(
        fm=SimpleNamespace(DEFAULT_OUT=manifest),
        AUDIT_DIR=audit_dir,
        RAW_ROOT=tmp_path / "raw",
        cell_complete=lambda e, c, r: (e, c, r) in complete_set,
        run_audit=lambda root, mpath: 0,
    )


@pytest.fixture
def no_budget(monkeypatch):
    monkeypatch.setattr(
        compare, "job_budget", lambda drv, batch, manifest: (30.0, 10.0)
    )
    return monkeypatch


def _run(tmp_path, gq, complete_set=frozenset({("eng", "c1", 0), ("eng", "c1", 1)})):
    drv_fake = _fake_driver(tmp_path, complete_set)
    return compare.run(
        "B1",
        results=str(tmp_path / "results"),
        commit="abc1234",
        gq=gq,
        drv=drv_fake,
        log=lambda m: None,
    )


def _cells(tmp_path):
    db = sqlite3.connect(tmp_path / "results" / "index.sqlite")
    try:
        return db.execute("SELECT cell_id, status FROM cells").fetchall(), db.execute(
            "SELECT tier, verdict FROM runs"
        ).fetchall()
    finally:
        db.close()


def test_run_queues_one_inline_job_and_records_pass(tmp_path, no_budget):
    gq = FakeQueue()
    status, _reasons, ids = _run(tmp_path, gq)
    assert status == "PASS" and ids == ["1-000001-" + gq.submitted[0][0]]
    label, argv, kw = gq.submitted[0]
    assert argv[-1] == "--inline" and "--batch" in argv and "B1" in argv
    assert not label.startswith(
        "fullcmp-"
    )  # the driver's foreign-job check must not count this job
    assert kw["quiet"] is True and kw["timeout_min"] == 30.0
    cells, runs = _cells(tmp_path)
    assert cells == [("compare:B1", "PASS")]
    assert ("compare", "PASS") in runs


def test_run_records_fail_on_missing_record(tmp_path, no_budget):
    status, _reasons, _ = _run(
        tmp_path, FakeQueue(), complete_set=frozenset({("eng", "c1", 0)})
    )
    assert status == "FAIL"
    assert _cells(tmp_path)[0] == [("compare:B1", "FAIL")]


def test_run_records_infra_on_driver_failure(tmp_path, no_budget):
    status, _reasons, _ = _run(tmp_path, FakeQueue(rc=1))
    assert status == "INFRA"
    assert _cells(tmp_path)[0] == [("compare:B1", "INFRA")]


def test_run_unknown_batch_refused(tmp_path):
    with pytest.raises(ValueError):
        compare.run(
            "B3",
            gq=FakeQueue(),
            drv=_fake_driver(tmp_path, set()),
            results=str(tmp_path),
        )


# ── the driver's --inline mode (scripts/research/fullcmp_run.py) ─────────────────────────────────────────


def _job(tmp_path, body, timeout_min=1.0, label="fullcmp-t-r0"):
    return drv.Job(
        label=label, batch="B1", engine="eng", group="g", rep=0, cells=[], est_min=0.1,
        cmd=["/bin/sh", str(tmp_path / f"{label}.sh")], timeout_min=timeout_min, script=body,
    )  # fmt: skip


def test_inline_runs_the_job_body_here_with_a_per_job_id(tmp_path, monkeypatch):
    monkeypatch.setenv("GPUQ_JOB_ID", "9999-000001-outer")
    out = tmp_path / "id.txt"
    jid, rc, state = drv.run_inline(
        _job(tmp_path, f'echo "$GPUQ_JOB_ID" > {out}\nexit 0\n')
    )
    assert (rc, state) == (0, "done")
    assert out.read_text().strip() == "9999-000001-outer/fullcmp-t-r0" == jid


def test_inline_reports_a_failing_body(tmp_path):
    _, rc, state = drv.run_inline(_job(tmp_path, "exit 3\n"))
    assert (rc, state) == (3, "failed")


def test_inline_timeout_is_reported_not_waited_out(tmp_path):
    _, rc, state = drv.run_inline(_job(tmp_path, "exec sleep 30\n", timeout_min=0.01))
    assert (rc, state) == (None, "timeout")


def test_inline_submit_never_calls_gpuq(tmp_path, monkeypatch):
    def no_subprocess_run(argv, *a, **kw):
        raise AssertionError(
            f"inline mode must not run a subprocess via run(): {argv[:3]}"
        )

    monkeypatch.setattr(drv, "INLINE", True)
    monkeypatch.setattr(drv.subprocess, "run", no_subprocess_run)
    assert drv._submit_and_wait(_job(tmp_path, "exit 0\n"))[1:] == (0, "done")


def test_inline_swap_preflight_runs_the_preflight_without_a_queue(
    tmp_path, monkeypatch
):
    seen = []
    monkeypatch.setattr(drv, "INLINE", True)
    monkeypatch.setattr(drv, "PREFLIGHT_DIR", tmp_path)
    monkeypatch.setattr(
        drv.subprocess,
        "run",
        lambda argv, **kw: seen.append(argv) or subprocess.CompletedProcess(argv, 0),
    )
    assert drv.swap_gate("B1") == 0
    assert seen and seen[0][0] == "env" and drv.GPUQ not in seen[0]


def test_inline_refuses_the_nested_submit_all(tmp_path, monkeypatch):
    monkeypatch.setattr(drv, "INLINE", True)
    with pytest.raises(RuntimeError):
        drv.submit_all([_job(tmp_path, "exit 0\n")])


# ── B4: agent records (fakes; an empty plan is INFRA, see test_run_b4_records_empty_plan_is_infra) ──────

B4_DONE = "B4: 2 jobs done, audit clean\n"
AGENT_CELLS = [{"engine": "yunshu", "cell": "B4.behaviour.yunshu.t1", "reps": 2}]
AGENT_EXPECTED = [
    ("yunshu", "B4.behaviour.yunshu.t1", 0),
    ("yunshu", "B4.behaviour.yunshu.t1", 1),
]
AGENT_SET = frozenset(AGENT_EXPECTED)


def test_judge_b5_pass_when_agent_records_present_and_audited():
    status, reasons = compare.judge(
        "B4", state="done", rc=0, log=B4_DONE, expected=list(AGENT_EXPECTED),
        complete=lambda e, c, r: True, audit_rc=lambda: 0,
    )  # fmt: skip
    assert status == "PASS", reasons


def test_judge_b5_fail_on_missing_agent_record_and_audit_not_consulted():
    calls = []
    status, reasons = compare.judge(
        "B4", state="done", rc=0, log=B4_DONE, expected=list(AGENT_EXPECTED),
        complete=lambda e, c, r: (e, c, r) != ("yunshu", "B4.behaviour.yunshu.t1", 1),
        audit_rc=lambda: calls.append(1) or 0,
    )  # fmt: skip
    assert status == "FAIL"
    assert reasons[0] == "missing record: yunshu/B4.behaviour.yunshu.t1 r1"
    assert calls == []


@pytest.mark.parametrize("log", ["B4: 2 jobs done\n", "B1: 2 jobs done, audit clean\n"])
def test_judge_b5_unaudited_is_infra(log):
    status, _ = compare.judge(
        "B4", state="done", rc=0, log=log, expected=list(AGENT_EXPECTED),
        complete=lambda e, c, r: True, audit_rc=lambda: 0,
    )  # fmt: skip
    assert status == "INFRA"


def _b5_driver(
    tmp_path, complete_set, *, audit_manifest=True, plan_jobs=1, audit_obj=None
):
    fake = _fake_driver(tmp_path, complete_set)
    (fake.AUDIT_DIR / "B1_audit_manifest.json").unlink()
    if audit_manifest:
        obj = audit_obj or {"reps": 2, "cells": AGENT_CELLS}
        (fake.AUDIT_DIR / "B4_audit_manifest.json").write_text(json.dumps(obj))
    fake.load_rows = lambda path: []
    fake.plan_batch = lambda rows, batch, pin: SimpleNamespace(
        jobs=[SimpleNamespace(timeout_min=1.0, stall_min=1.0)] * plan_jobs
    )
    fake.PIN_PATH = tmp_path / "pin.json"
    fake.PIN_PATH.write_text("{}")
    return fake


def _run_b5(tmp_path, gq, drv_fake):
    return compare.run(
        "B4",
        results=str(tmp_path / "results"),
        commit="abc1234",
        gq=gq,
        drv=drv_fake,
        log=lambda m: None,
    )


def test_run_b4_records_pass_records_compare_b5(tmp_path):
    gq = FakeQueue(log=B4_DONE)
    status, _reasons, _ = _run_b5(tmp_path, gq, _b5_driver(tmp_path, AGENT_SET))
    assert status == "PASS" and len(gq.submitted) == 1
    assert _cells(tmp_path)[0] == [("compare:B4", "PASS")]


def test_run_b4_records_missing_agent_record_records_fail(tmp_path):
    status, _reasons, _ = _run_b5(
        tmp_path, FakeQueue(log=B4_DONE), _b5_driver(tmp_path, {AGENT_EXPECTED[0]})
    )
    assert status == "FAIL"
    assert _cells(tmp_path)[0] == [("compare:B4", "FAIL")]


def test_run_b4_records_without_audit_manifest_records_infra(tmp_path):
    status, reasons, _ = _run_b5(
        tmp_path,
        FakeQueue(log=B4_DONE),
        _b5_driver(tmp_path, AGENT_SET, audit_manifest=False),
    )
    assert status == "INFRA" and "wrote no audit manifest" in reasons[0]
    assert _cells(tmp_path)[0] == [("compare:B4", "INFRA")]


def test_run_b4_records_agent_rows_not_in_harness_are_infra(tmp_path):
    # the audit manifest as fullcmp_audit_manifest writes it for agent rows: listed under not_in_harness, no cells
    obj = {
        "reps": 2,
        "cells": [],
        "not_in_harness": [{"id": "B4.behaviour.yunshu.t1", "reason": "agent rows"}],
    }
    gq = FakeQueue(log=B4_DONE)
    status, reasons, _ = _run_b5(
        tmp_path, gq, _b5_driver(tmp_path, AGENT_SET, audit_obj=obj)
    )
    assert status == "INFRA" and "expects no record" in reasons[0]
    assert _cells(tmp_path)[0] == [("compare:B4", "INFRA")]


def test_run_b4_records_empty_plan_is_infra_and_queues_nothing(tmp_path):
    gq = FakeQueue(log=B4_DONE)
    status, reasons, jobs = _run_b5(
        tmp_path, gq, _b5_driver(tmp_path, AGENT_SET, plan_jobs=0)
    )
    assert status == "INFRA" and jobs == [] and gq.submitted == []
    assert "plans no job" in reasons[0]
    assert _cells(tmp_path)[0] == [("compare:B4", "INFRA")]
