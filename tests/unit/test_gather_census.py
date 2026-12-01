import importlib.util
from pathlib import Path

import pytest

mx = pytest.importorskip("mlx.core")

spec = importlib.util.spec_from_file_location(
    "gather_census", Path(__file__).parents[2] / "scripts/research/gather_census.py"
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_count_sites_counts_take_and_getitem_and_restores_mlx():
    take, getitem = mx.take, mx.array.__getitem__
    a = mx.arange(6)

    def build():
        mx.take(a, mx.array([1, 2]))
        a[mx.array([0])]

    counts = mod.count_sites(build)
    assert sum(n for (kind, _), n in counts.items() if kind == "take") == 1
    assert sum(n for (kind, _), n in counts.items() if kind == "getitem") == 1
    assert mx.take is take and mx.array.__getitem__ is getitem
