"""--serving-ok is only for jobs that fit beside production (12-18: an 85 GB serving-ok capture reset the host)."""

import importlib
import sys
from pathlib import Path

import pytest

DEV = Path(__file__).resolve().parents[2] / "scripts" / "dev"


@pytest.fixture
def jobs(tmp_path, monkeypatch):
    monkeypatch.setenv("GPUQ_DIR", str(tmp_path))
    sys.path.insert(0, str(DEV))
    import gpuq_jobs as module

    return importlib.reload(module)


def test_small_serving_ok_job_bypasses(jobs):
    assert jobs.serving_ok({"serving_ok": True, "mem_gb": 0.0})
    assert jobs.serving_ok({"serving_ok": True, "mem_gb": jobs.SERVING_OK_MAX_GB})


def test_big_serving_ok_job_does_not(jobs):
    # the record that reset the host on 12-18
    assert not jobs.serving_ok(
        {"serving_ok": True, "mem_gb": 85.0, "mem_requested_gb": 85.0}
    )
    # an overrun raise counts too
    assert not jobs.serving_ok(
        {"serving_ok": True, "mem_gb": 10.0, "mem_requested_gb": 70.0}
    )


def test_not_requested(jobs):
    assert not jobs.serving_ok({"mem_gb": 1.0})


def test_submit_refuses_big_serving_ok(tmp_path, monkeypatch):
    monkeypatch.setenv("GPUQ_DIR", str(tmp_path))
    sys.path.insert(0, str(DEV))
    import gpuq

    gpuq = importlib.reload(gpuq)
    with pytest.raises(ValueError, match="serving-ok"):
        gpuq.submit(["true"], "big", 20, -3, serving_ok=True, mem_gb=85.0)
