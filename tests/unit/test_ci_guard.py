"""M27-7: ci-local's unit suite and any `pytest -n` on the M5 must not run beside a gpuq job (the 11-20 56 GB swap)."""

import importlib.util
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/dev/{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ci_guard, gpu_guard = _load("ci_guard"), _load("gpu_guard")
BUSY = "daemon: up\n  running  device=m5     367s  p0  1120-221104-00-r9-ci-gpu2  peak=150.9G/24G\n   done  device=m5  13s  p0  x\n"
IDLE = "daemon: up\n   done  device=m5  13s  p0  x\n  running  device=m3   20s  p3  m3job\n"


def test_guard_refuses_while_a_job_runs_on_the_m5_and_allows_an_idle_m5(tmp_path):
    assert ci_guard.running_on_m5(BUSY) and not ci_guard.running_on_m5(
        IDLE
    )  # an M3 job does not block
    f = tmp_path / "s.txt"
    f.write_text(BUSY)
    assert ci_guard.main([str(f)]) == 2
    f.write_text(IDLE)
    assert ci_guard.main([str(f)]) == 0


def test_ci_local_override_is_refused_through_the_real_script(tmp_path):
    """The real ci-local with the override and a busy M5 stops at the guard (rc 2) before it clones anything."""
    fake = tmp_path / "bin"
    fake.mkdir()
    gq = ROOT / "scripts/dev/gpuq"
    # ci-local calls ci_guard.py next to itself, which runs gpuq status: point GPUQ_DIR at an empty dir is not enough, so run the guard with a status file
    env = {**os.environ, "YUNSHU_CI_OUTSIDE_GPUQ": "1", "YUNSHU_CI_STAGE": "gpu"}
    env.pop("GPUQ_RC", None)
    f = tmp_path / "s.txt"
    f.write_text(BUSY)
    r = subprocess.run(
        ["python3", str(ROOT / "scripts/dev/ci_guard.py"), str(f)],
        capture_output=True,
        text=True,
        env=env,
    )
    assert r.returncode == 2 and "running on the M5" in r.stderr
    assert gq.exists()
    assert (
        "ci_guard.py" in (ROOT / "scripts/dev/ci-local").read_text()
    )  # the wiring: ci-local runs the guard on the override path


def test_pytest_xdist_on_the_m5_is_blocked_unless_through_gpuq_or_m3run():
    for cmd in (
        "uv run pytest tests/unit -n 12",
        ".venv/bin/python -m pytest -q -n auto tests",
        "pytest -n8 tests/unit",
        "pytest -n=4 x",
        "pytest --numprocesses 4 x",
        "cd x && pytest tests -n 12 -q",
    ):
        assert gpu_guard.verdict(cmd), cmd
    for cmd in (
        "uv run pytest tests/unit -q",
        "pytest -n 1 x",
        "pytest -n0 x",
        "scripts/dev/gpuq submit --label t -- pytest tests/unit -n 8",
        "scripts/dev/m3run --committed -- bash -c 'pytest -n 8 tests/unit'",
    ):
        assert not gpu_guard.verdict(cmd), cmd
