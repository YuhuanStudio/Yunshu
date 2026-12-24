"""The comparison of a row's state (tests/support/row_state.py) sees one changed array and one changed number."""

import pytest

mx = pytest.importorskip("mlx.core")

from tests.support.row_state import state


def _hashes(cache) -> dict:
    out: dict = {}
    state(cache, "cache", out, set())
    return out


@pytest.mark.parametrize("dtype", ["bfloat16", "float32", "int32"])
def test_a_changed_array_or_number_is_seen(dtype):
    from mlx_vlm.models.cache import KVCache

    cache = KVCache()
    part = mx.arange(64, dtype=getattr(mx, dtype)).reshape(1, 2, 8, 4)
    cache.update_and_fetch(part, part)
    before = _hashes([cache])
    assert sum(isinstance(v, tuple) for v in before.values()) == 2
    assert _hashes([cache]) == before
    kept = cache.keys
    cache.keys = kept + 1
    assert [k for k, v in _hashes([cache]).items() if v != before[k]] == [
        "cache[0].keys"
    ]
    cache.keys = kept
    assert _hashes([cache]) == before
    cache.offset += 1
    assert _hashes([cache]) != before


def test_the_index_and_kv_of_a_qwen4_cache_are_seen():
    language = pytest.importorskip("mlx_vlm.models.qwen4_exp.language")
    from yunshu_engine.arch.qwen4.kernels import qsa_index_capacity as capacity

    capacity.install()
    try:
        cache = language.QSAKVCache()
        part = mx.ones((1, 2, 8, 4), dtype=mx.bfloat16)
        cache.update_and_fetch(part, part)
        cache.update_indexer(mx.ones((1, 8, 4)), mx.arange(8)[None])
        before = _hashes([cache])
        cache.keys = cache.keys + 1
        changed = _hashes([cache])
        assert changed != before
        cache.index_keys = cache.index_keys + 1
        assert _hashes([cache]) != changed
    finally:
        capacity.uninstall()
