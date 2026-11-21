import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "tail_lane_vs_nax",
    Path(__file__).parents[2] / "scripts/research/tail_lane_vs_nax.py",
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_helpers():
    assert mod.summarize([0.0, 3.0, 1.0, 2.0]) == 2.0
    assert all(n % 64 == 0 and k % 64 == 0 for _, n, k, _, _ in mod.SHAPES)
    t = mod.model_total_ms({"mlp.down4": 1.0, "mlp.down5": 2.0, "gdn.qkv": 1.0})
    assert t == {"low": 64 + 48, "high": 128 + 48}
