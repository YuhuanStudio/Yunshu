"""M6: the machine-state canary (pure drift check and the speed-stage wiring)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import abrun, canary  # noqa: E402

A = {"matmul_ms": 10.0, "copy_gbps": 500.0}


def test_in_band_and_drift():
    ok, why = canary.in_band(A, {"matmul_ms": 10.2, "copy_gbps": 495.0})
    assert ok and "matmul_ms +2.0 %" in why
    ok, why = canary.in_band(A, {"matmul_ms": 11.5, "copy_gbps": 500.0})
    assert not ok and "drifted" in why and "+15.0 %" in why


def test_a_missing_sample_is_not_in_band():
    assert (
        canary.in_band(None, A)[0] is False
        and canary.in_band(A, {"matmul_ms": 0, "copy_gbps": 1})[0] is False
    )
    with pytest.raises(ValueError):
        canary.drift(A, {"matmul_ms": 1.0})


def stage(monkeypatch, pre, post, inner):
    """The canaries come from the speed job itself: they travel in the pairs stage's numbers."""
    r = object.__new__(abrun.Runner)
    inner = {**inner, "numbers": {**inner["numbers"], "canary_samples": (pre, post)}}
    monkeypatch.setattr(abrun.Runner, "stage_speed_pairs", lambda self: inner)
    return r.stage_speed()


def result(status, reasons=()):
    return {"name": "speed", "status": status, "reasons": list(reasons), "numbers": {}}


def test_a_drifting_machine_turns_a_speed_pass_into_inconclusive(monkeypatch):
    monkeypatch.setattr(
        abrun.Runner,
        "stage_result",
        lambda self, name, fail, infra, nums, inc=None: {
            "name": name,
            "status": "INCONCLUSIVE" if inc else "PASS",
            "reasons": inc or [],
            "numbers": nums,
        },
    )
    out = stage(monkeypatch, A, {"matmul_ms": 12.0, "copy_gbps": 500.0}, result("PASS"))
    assert (
        out["status"] == "INCONCLUSIVE"
        and out["reasons"][0].startswith("canary: machine speed drifted")
        and out["numbers"]["canary"]["in_band"] is False
    )


def test_a_quiet_machine_keeps_the_verdict_and_records_the_canary(monkeypatch):
    out = stage(monkeypatch, A, {"matmul_ms": 10.1, "copy_gbps": 499.0}, result("PASS"))
    assert out["status"] == "PASS" and out["numbers"]["canary"]["in_band"] is True


def test_a_stage_already_infra_keeps_its_reason(monkeypatch):
    out = stage(monkeypatch, None, A, result("INFRA", ["job failed"]))
    assert out["status"] == "INFRA" and out["reasons"] == ["job failed"]


def test_the_canary_brackets_the_accepted_attempt_inside_the_speed_job(
    tmp_path, monkeypatch
):
    """fv2-negctrl4-4pct-fn: the pre canary (402-579% foreign CPU, 464 GB/s) was taken at 18:06, the accepted rerun ran at 23:14 and the post canary at 00:05
    (503 GB/s): +8.4% over six hours was called drift. The worker now samples the canary before its servers load and after they stop."""
    import json
    from types import SimpleNamespace

    from yunshu_verify import cli_ab, pairedspeed

    spec = {"run_id": "r", "canary": True}
    f = tmp_path / "s.json"
    f.write_text(json.dumps(spec))
    ev = tmp_path / "e.jsonl"
    seen = []
    monkeypatch.setattr(pairedspeed, "worker", lambda s, emit: seen.append("worker"))
    monkeypatch.setattr(
        canary,
        "measure",
        lambda: seen.append("measure") or {"matmul_ms": 2.4, "copy_gbps": 480.0},
    )
    assert (
        cli_ab.cmd_speed_pairs_worker(
            SimpleNamespace(spec=str(f), events=str(ev), check=False)
        )
        == 0
    )
    assert seen == ["measure", "worker", "measure"], (
        "pre canary, the paired run, post canary"
    )
    rows = [json.loads(x) for x in ev.read_text().splitlines()]
    assert [(r["t"], r.get("phase")) for r in rows] == [
        ("canary", "pre"),
        ("canary", "post"),
        ("complete", None),
    ]
    seen.clear()
    # a spec without the flag (a conc job, the tests' fake workers) takes no canary
    f.write_text(json.dumps({"run_id": "r"}))
    ev.write_text("")
    assert cli_ab.cmd_speed_pairs_worker(
        SimpleNamespace(spec=str(f), events=str(ev), check=False)
    ) == 0 and seen == ["worker"]


def test_a_canary_that_failed_to_measure_leaves_no_sample_and_the_stage_fails_closed(
    tmp_path, monkeypatch
):
    import json
    from types import SimpleNamespace

    from yunshu_verify import cli_ab, pairedspeed

    f = tmp_path / "s.json"
    f.write_text(json.dumps({"run_id": "r", "canary": True}))
    ev = tmp_path / "e.jsonl"
    monkeypatch.setattr(pairedspeed, "worker", lambda s, emit: None)
    monkeypatch.setattr(
        canary, "measure", lambda: (_ for _ in ()).throw(RuntimeError("no GPU"))
    )
    assert (
        cli_ab.cmd_speed_pairs_worker(
            SimpleNamespace(spec=str(f), events=str(ev), check=False)
        )
        == 0
    )
    assert "no GPU" in ev.read_text() and canary.in_band(None, A)[0] is False
