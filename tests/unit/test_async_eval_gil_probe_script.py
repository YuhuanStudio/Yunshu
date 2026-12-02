"""scripts/research/async_eval_gil_probe.py: the graph builder (CPU only, plain floats)."""

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "async_eval_gil_probe",
    Path(__file__).resolve().parents[2] / "scripts/research/async_eval_gil_probe.py",
)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


def test_spin_applies_the_op_n_times():
    assert abs(probe.spin(2, 1.0) - ((1.0 * 1.0001 + 0.5) * 1.0001 + 0.5)) < 1e-12
    assert probe.spin(0, 3.0) == 3.0
