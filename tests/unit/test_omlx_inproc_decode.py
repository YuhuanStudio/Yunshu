"""scripts/research/omlx_inproc_decode.py: helper (CPU only)."""

import importlib.util
from pathlib import Path

path = Path(__file__).parents[2] / "scripts/research/omlx_inproc_decode.py"
spec = importlib.util.spec_from_file_location("omlx_inproc_decode", path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_median():
    assert mod.median([3.0, 1.0, 2.0]) == 2.0
