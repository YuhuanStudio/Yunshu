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
    r = object.__new__(abrun.Runner)
    seq = iter([pre, post])
    monkeypatch.setattr(abrun.Runner, "canary", lambda self, tag: next(seq))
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
