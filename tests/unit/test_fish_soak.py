"""The numbers scripts/research/fish_soak.py reports, without a server."""

import importlib.util
from pathlib import Path

PATH = Path(__file__).resolve().parents[2] / "scripts" / "research" / "fish_soak.py"
spec = importlib.util.spec_from_file_location("fish_soak", PATH)
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)


def test_percentiles():
    values = [float(x) for x in range(1, 101)]
    assert run.percentile(values, 0.5) == 50 and run.percentile(values, 0.95) == 95
    assert run.percentile([7.0], 0.95) == 7 and run.percentile([], 0.5) is None


def test_growth_is_measured_after_warm_up():
    samples = [(t, 10.0 if t < 60 else 40.0 + t / 600) for t in range(0, 601, 5)]
    got = run.memory_summary(samples, warmup_s=60)
    assert got["peak_gib"] == 41.0 and 0.7 < got["growth_gib"] < 0.9
    assert "growth_gib" not in run.memory_summary(samples[:20], warmup_s=60)
