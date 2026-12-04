"""Canary: unit tests cannot reach the real GPU queue, the telemetry dir, or the Yunshu raw roots.
A failure here means the sandbox in conftest.py stopped covering a path (2026-11-04 leak)."""

from __future__ import annotations

import os
import subprocess

import pytest

from yunshu_verify import paths as _vpaths

REAL_QUEUE = f"{_vpaths.GPUQ_DIR_DEFAULT}"
REAL_RAW = "/Volumes/Micron/yunshu-fullcmp"


def test_env_points_every_result_dir_into_tmp(tmp_path):
    for var in ("GPUQ_DIR", "TFB_TELEMETRY_DIR", "TFB_OUT", "QUIET_DIR"):
        value = os.environ[var]
        assert value.startswith(str(tmp_path.parent)), (var, value)
        # a gpuq job's TMPDIR lives under the real queue dir, so the test asks for the tmp dir itself,
        # and only refuses the real queue dir or the real result root as the value
        assert value != REAL_QUEUE and not value.startswith(REAL_RAW), var


def test_a_gpuq_submit_on_the_real_queue_is_refused(monkeypatch):
    monkeypatch.setenv("GPUQ_DIR", REAL_QUEUE)
    with pytest.raises(RuntimeError, match="real queue"):
        subprocess.run(
            [
                f"{_vpaths.MAIN_CHECKOUT}/scripts/dev/gpuq",
                "submit",
                "--",
                "true",
            ]
        )


def test_a_popen_on_the_real_queue_is_refused(monkeypatch):
    monkeypatch.setenv("GPUQ_DIR", REAL_QUEUE)
    with pytest.raises(RuntimeError, match="real queue"):
        subprocess.Popen(
            [
                f"{_vpaths.MAIN_CHECKOUT}/scripts/dev/gpuq",
                "run",
                "--",
                "true",
            ]
        )
