"""scripts/research/step_kernels_server.py: dump parsing and the per-token table (CPU)."""

import importlib.util
import sys
from pathlib import Path

root = Path(__file__).parents[2] / "scripts/research"
sys.path.insert(0, str(root))
spec = importlib.util.spec_from_file_location(
    "step_kernels_server", root / "step_kernels_server.py"
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_parse_and_per_token():
    names = mod.parse_dump("a\t1,1,1\tx\nb\t2,1,1\tx\na\t1,1,1\tx\n\n")
    assert names == {"a": 2, "b": 1}
    window = {"t0": 1.0, "t1": 2.0}
    assert mod.tokens_in(window, 130.0) == 130.0
    prof = {"top": [{"name": "a", "count": 2, "total_us": 40.0}]}
    out = mod.per_token(names, prof, 2)
    assert out["dispatches_per_token"] == 1.5
    assert out["kernels"][0] == {
        "name": "a",
        "dispatches_per_token": 1.0,
        "gpu_us_per_token": 20.0,
    }
