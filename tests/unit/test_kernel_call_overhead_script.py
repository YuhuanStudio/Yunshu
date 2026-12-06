import importlib.util
from pathlib import Path

SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "scripts"
    / "research"
    / "kernel_call_overhead.py"
)


def test_helpers():
    spec = importlib.util.spec_from_file_location("kco", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.per_call_us(0.001, 10) == 100.0
    assert mod.median_us([0.002, 0.001, 0.003], 2) == 1000.0
