"""PM-SWEEP-427: ci-local prints the M5 probe line (describe) and the guard's exit codes stay unchanged."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "ci_guard", ROOT / "scripts/dev/ci_guard.py"
)
ci_guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ci_guard)
BUSY = "daemon: up\n  running  device=m5     367s  p0  1120-221104-00-r9-ci-gpu2  peak=150.9G/24G\n"
IDLE = "daemon: up\n   done  device=m5  13s  p0  x\n"


def test_describe_reports_idle_and_busy(monkeypatch):
    monkeypatch.setattr(ci_guard, "gpuq_status_text", lambda: (0, IDLE))
    assert ci_guard.describe() == "m5 probe: idle (no running device=m5 job)"
    monkeypatch.setattr(ci_guard, "gpuq_status_text", lambda: (0, BUSY))
    assert ci_guard.describe().startswith("m5 probe: busy (running  device=m5")


def test_describe_fails_closed_when_status_fails(monkeypatch):
    monkeypatch.setattr(ci_guard, "gpuq_status_text", lambda: (3, ""))
    assert ci_guard.describe() == "m5 probe: busy (gpuq status failed rc 3; refusing)"


def test_main_exit_codes_unchanged(monkeypatch, capsys):
    monkeypatch.setattr(ci_guard, "gpuq_status_text", lambda: (0, BUSY))
    assert ci_guard.main([]) == 2
    monkeypatch.setattr(ci_guard, "gpuq_status_text", lambda: (0, IDLE))
    assert ci_guard.main([]) == 0
    monkeypatch.setattr(ci_guard, "gpuq_status_text", lambda: (5, ""))
    assert ci_guard.main([]) == 2
    assert "gpuq status failed (rc 5)" in capsys.readouterr().err
    assert ci_guard.main(["--describe"]) == 0
