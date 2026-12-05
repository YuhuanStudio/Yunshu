"""scripts/research/weights_recopy_probe.py: helpers (CPU only)."""

import importlib.util
from pathlib import Path

path = Path(__file__).parents[2] / "scripts/research/weights_recopy_probe.py"
spec = importlib.util.spec_from_file_location("weights_recopy_probe", path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_median_and_leaf_count():
    assert mod.median([3.0, 1.0, 2.0]) == 2.0
    assert mod.tree_leaves_count({"a": [1, 2], "b": {"c": 3}}) == 3
