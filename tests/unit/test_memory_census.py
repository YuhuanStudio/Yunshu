"""memory_census walks every gc-tracked object. In a pytest worker that has run thousands of tests the heap is huge and one walk
took 10-15 s (MS-157: three walks were 37 s of the M3 suite), so each scenario runs in a fresh interpreter where the walk is a
fraction of a second and no other test's leftovers can reach it."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

SCENARIOS = {
    "names_the_holding_attribute": """
class _Holder:
    def __init__(self):
        self.keys = mx.zeros((1024, 1024), dtype=mx.float32)  # 4 MiB
        self.layers = [mx.zeros((512, 1024), dtype=mx.float32)]  # 2 MiB

h = _Holder()
mx.eval(h.keys, h.layers[0])
out = census(min_mib=1.0)
holders = {g["holder"]: g for g in out["holders"]}
assert holders["_Holder.keys"]["mib"] == 4.0, holders
assert any(k.startswith("_Holder.layers") for k in holders), holders
assert out["counted_mib"] >= 6.0, out["counted_mib"]
""",
    "skips_small_arrays": """
small = mx.zeros((8,))
mx.eval(small)
assert all(g["mib"] >= 1.0 for g in census(min_mib=1.0)["holders"])
""",
    # isinstance() on a dead weakref.proxy raises ReferenceError: the walk over every tracked object must skip it (found by the
    # random-order pass: another test left such a proxy in the heap)
    "survives_a_dead_weak_proxy_of_an_array": """
import weakref

a = mx.zeros((8,))
proxy = weakref.proxy(a)
del a
keep = [proxy]
out = census(min_mib=1.0)
assert "holders" in out
""",
}

PRELUDE = (
    "import os\nimport mlx.core as mx\nfrom yunshu_engine.memory_census import census\n"
    # the child is not pytest: it chooses the device of a CPU-only run itself
    "if os.environ.get('YUNSHU_TEST_CPU') == '1': mx.set_default_device(mx.cpu)\n"
)


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_census(name):
    pytest.importorskip("mlx.core")
    r = subprocess.run(
        [sys.executable, "-c", PRELUDE + SCENARIOS[name]],
        capture_output=True,
        text=True,
        timeout=120,
        env={**__import__("os").environ, "PYTHONPATH": str(ROOT / "python")},
    )
    assert r.returncode == 0, r.stderr[-2000:]
