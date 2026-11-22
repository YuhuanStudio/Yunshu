"""scripts/research/apc_restore_bits.py: the leaf flattening and diff that name the first differing cache piece."""

import importlib.util
import sys
from pathlib import Path

import pytest

mx = pytest.importorskip("mlx.core")

from mlx_vlm.models.cache import (  # noqa: E402
    ArraysCache,
    CacheList,
    KVCache,
    PoolingCache,
)

SCRIPT = Path(__file__).parents[2] / "scripts/research/apc_restore_bits.py"


@pytest.fixture(autouse=True)
def cpu_arrays():
    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(device)


def load():
    sys.path.insert(0, str(SCRIPT.parent))
    spec = importlib.util.spec_from_file_location("apc_restore_bits", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def layout(seed=0.0, rem=2):
    rec = ArraysCache(2)
    rec.cache = [mx.ones((1, 4)) * seed, mx.ones((1, 4))]
    kv = KVCache()
    kv.keys = mx.ones((1, 2, 8, 4)) * seed
    kv.values = mx.ones((1, 2, 8, 4))
    kv.offset = 6
    pool = PoolingCache(4)
    pool.buf_kv = mx.ones((1, 4, 3)) * seed
    pool.buf_gate = mx.ones((1, 4, 3))
    pool.remainder = rem
    pool.pooled = mx.ones((1, 5, 3))
    return [rec, CacheList(kv, KVCache(), pool)]


def test_leaves_name_every_native_piece_and_cut_kv_at_the_offset():
    m = load()
    names = [n for c in layout() for n, _ in m.leaves(c)]
    assert any(n.endswith(".keys") for n in names)
    assert any("PoolingCache.buf_kv" in n for n in names)
    assert any("PoolingCache.pooled" in n for n in names)
    keys = next(x for n, x in m.leaves(layout()[1]) if n.endswith(".keys"))
    assert keys.shape[-2] == 6  # padding beyond the offset is not state


def test_diff_is_empty_for_equal_caches_and_names_the_first_changed_piece():
    m = load()
    assert m.diff(layout(), layout()) == []
    bad = m.diff(layout(), layout(seed=1.0))
    assert bad and "ArraysCache" in bad[0]
    assert any("remainder" in n for n in m.diff(layout(rem=2), layout(rem=3)))
