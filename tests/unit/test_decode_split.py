import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "decode_split", Path(__file__).parents[2] / "scripts/research/decode_split.py"
)
ds = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ds)


def test_median_and_slope():
    steps = [
        {"total": 0.010 + i * 1e-4, "cats": {"gdn": 0.002}, "calls": {"gdn": 30}}
        for i in range(5)
    ]
    r = ds.median_steps(steps)
    assert r["step_ms"] == 10.2 and r["gdn_ms"] == 2.0 and r["gdn_calls"] == 30
    assert r["qsa_calls"] == 0
    s = ds.slopes({1: {**r}, 5: {**r, "step_ms": 18.2}})
    assert s["step_ms"] == 2.0 and s["gdn_ms"] == 0.0
