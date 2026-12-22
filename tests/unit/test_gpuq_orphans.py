"""A child job whose parent job has ended is cancelled; a quality parent gets a long default stall."""

import importlib.util
import json
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "gpuq", Path(__file__).resolve().parents[2] / "scripts" / "dev" / "gpuq.py"
)
sys.path.insert(0, str(Path(spec.origin).parent))
gpuq = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gpuq)


def _write(root: Path, rows: list[dict]) -> None:
    for r in rows:
        (root / f"{r['id']}.json").write_text(json.dumps(r))


def _setup(tmp_path, monkeypatch, rows):
    jobs = tmp_path / "jobs"
    jobs.mkdir(exist_ok=True)
    monkeypatch.setattr(gpuq.paths, "jobs", jobs, raising=False)
    _write(jobs, rows)
    return jobs


def child(jid, parent, state="running", **kw):
    return {
        "id": jid,
        "state": state,
        "env": {gpuq.PARENT_ENV: parent},
        **kw,
    }


def test_children_of_an_ended_parent_are_cancelled_whatever_their_state(
    tmp_path, monkeypatch
):
    for pstate in ("failed", "stalled", "cancelled", "done", "timeout", "lost"):
        rows = [
            {"id": "P", "state": pstate, "env": {}},
            child("c1", "P", "running"),
            child("c2", "P", "pending"),
            {"id": "other", "state": "running", "env": {}},
        ]
        d = tmp_path / pstate
        d.mkdir()
        j = _setup(d, monkeypatch, rows)
        assert sorted(gpuq._cancel_orphans(rows)) == ["c1", "c2"], pstate
        rec = json.loads((j / "c1.json").read_text())
        assert rec["cancel"] is True and "parent P" in rec["cancel_reason"]
        assert "cancel" not in json.loads((j / "other.json").read_text())


def test_children_of_a_live_parent_are_left_alone(tmp_path, monkeypatch):
    rows = [
        {"id": "P", "state": "running", "env": {}},
        child("c1", "P", "running"),
        child("c2", "P", "pending"),
    ]
    _setup(tmp_path, monkeypatch, rows)
    assert gpuq._cancel_orphans(rows) == []


def test_an_unknown_parent_and_an_already_cancelled_child_are_left_alone(
    tmp_path, monkeypatch
):
    rows = [child("c1", "gone", "running"), child("c2", "P", "running", cancel=True)]
    rows.append({"id": "P", "state": "failed", "env": {}})
    _setup(tmp_path, monkeypatch, rows)
    assert gpuq._cancel_orphans(rows) == []


def test_a_quality_parent_defaults_to_a_long_stall_and_other_jobs_do_not():
    long = gpuq.PARENT_STALL_S / 60
    for cmd in (
        ["yunshu-verify", "quality", "m", "--base", "a"],
        ["/x/.venv/bin/yv", "quality", "m"],
        ["python", "scripts/dev/yv", "quality"],
    ):
        assert gpuq.default_stall_min(cmd) == long, cmd
    assert gpuq.default_stall_min(["python", "bench.py"]) == gpuq.STALL_S / 60
    assert gpuq.default_stall_min(["yunshu-verify", "ab", "m"]) == gpuq.STALL_S / 60


def test_verify_submit_env_carries_the_parent_job(monkeypatch):
    from yunshu_verify import gpuq as vg

    monkeypatch.setenv("GPUQ_JOB_ID", "1220-190000-00-q")
    env = vg._submit_env("branch")
    assert env["GPUQ_PARENT_JOB"] == "1220-190000-00-q" and env["YV_LINE"] == "branch"
    monkeypatch.delenv("GPUQ_JOB_ID")
    assert vg._submit_env("") is None


def test_a_requeued_job_is_announced_in_wait_and_status(tmp_path, monkeypatch, capsys):
    import gpuq_views as views

    note = views.requeue_note(
        {"requeued_as": "N2", "cancel_reason": "memory for p>=0 work"}
    )
    assert "REQUEUED as N2" in note and "wait on N2" in note
    assert views.requeue_note({"id": "x"}) == ""
    row = {
        "id": "J1",
        "state": "cancelled",
        "rc": -2,
        "requeued_as": "J2",
        "cancel_reason": "memory for p>=0 work",
    }
    monkeypatch.setattr(views, "_read", lambda p: row)
    monkeypatch.setattr(views, "_output_issues", lambda j: [])
    views.wait(["J1"])
    cap = capsys.readouterr()
    assert "J1: REQUEUED as J2" in cap.out and "REQUEUED as J2" in cap.err
