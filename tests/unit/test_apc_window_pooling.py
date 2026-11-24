"""Prefix cache for a windowed + compressed-pooling cache layout (DeepSeek-V4 style):
every component snapshots its full native state, so a checkpoint restores exactly."""

from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")

from mlx_vlm.apc_adapters import clone_cache_entry  # noqa: E402
from mlx_vlm.models.cache import CacheList, PoolingCache, RotatingKVCache  # noqa: E402

from yunshu_engine.apc_manager import prefix_cache_admitted  # noqa: E402


@pytest.fixture(autouse=True)
def cpu_arrays():
    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(device)


def _layout(window=8, ratio=4):
    return [
        RotatingKVCache(max_size=window),
        CacheList(RotatingKVCache(max_size=window), PoolingCache(ratio)),
        CacheList(
            RotatingKVCache(max_size=window), PoolingCache(ratio), PoolingCache(ratio)
        ),
    ]


def _model(caches):
    return SimpleNamespace(make_cache=lambda: caches)


def _feed(entry, start, n):
    """Advance one cache entry by ``n`` tokens that begin at absolute position ``start``."""
    base = mx.arange(start, start + n, dtype=mx.float32)
    kv = mx.broadcast_to(base[None, None, :, None], (1, 1, n, 4))
    parts = entry.caches if isinstance(entry, CacheList) else (entry,)
    for part in parts:
        if isinstance(part, RotatingKVCache):
            part.update_and_fetch(kv, kv)
        else:
            flat = kv[:, 0]
            ready, _, _ = part.accumulate_windows(flat, flat, start)
            part.update_and_fetch(ready[:, :: part.ratio])


def test_window_and_pooling_layout_is_admitted():
    assert prefix_cache_admitted(_model(_layout()))


def test_a_cache_without_a_snapshot_contract_is_still_refused():
    class Opaque:
        pass

    assert not prefix_cache_admitted(_model([Opaque()]))


def test_a_windowed_class_that_labels_windowed_but_cannot_clone_is_refused():
    """gemma3 text: mlx-lm's own RotatingKVCache has no meta_state, so every store of it failed after a successful admission."""
    pytest.importorskip("mlx_lm")
    from mlx_lm.models.cache import RotatingKVCache as LmRotatingKVCache

    from yunshu_engine.apc_manager import prefix_cache_refusal

    refusal = prefix_cache_refusal(_model([LmRotatingKVCache(max_size=8)]))
    assert refusal is not None and "RotatingKVCache" in refusal
    assert prefix_cache_refusal(_model(_layout())) is None  # mlx-vlm's own windowed class (gemma-4) stays admitted


@pytest.mark.parametrize("which", [0, 1, 2])
def test_clone_restores_each_component_exactly(which):
    entry = _layout()[which]
    _feed(
        entry, 0, 11
    )  # past the window and off the pooling ratio: remainder is non-empty
    targets = []
    copy = clone_cache_entry(entry, min_capacity_tokens=None, eval_targets=targets)
    mx.eval(targets)
    src = entry.caches if isinstance(entry, CacheList) else (entry,)
    dst = copy.caches if isinstance(copy, CacheList) else (copy,)
    assert [type(c) for c in src] == [type(c) for c in dst]
    for a, b in zip(src, dst, strict=False):
        if isinstance(a, RotatingKVCache):
            assert (a.offset, a._idx, a.max_size, a.keep) == (
                b.offset,
                b._idx,
                b.max_size,
                b.keep,
            )
            assert mx.array_equal(a.keys, b.keys).item()
        else:
            assert (a.ratio, a.remainder) == (b.ratio, b.remainder)
            assert a.remainder == 11 % 4
            assert mx.array_equal(
                a.buf_kv[:, : a.remainder], b.buf_kv[:, : b.remainder]
            ).item()
            assert (a.pooled is None) == (b.pooled is None)
            if a.pooled is not None:
                assert mx.array_equal(a.pooled, b.pooled).item()


def test_pooling_resumes_across_a_non_aligned_split_like_a_straight_run():
    flat = mx.arange(10, dtype=mx.float32)[None, :, None] * mx.ones((1, 10, 2))
    whole = PoolingCache(4)
    w_kv, _, w_base = whole.accumulate_windows(flat, flat, 0)

    first = PoolingCache(4)
    first.accumulate_windows(flat[:, :6], flat[:, :6], 0)
    restored = clone_cache_entry(first, min_capacity_tokens=None, eval_targets=[])
    r_kv, _, r_base = restored.accumulate_windows(flat[:, 6:], flat[:, 6:], 6)
    # the window that straddles the split completes from the restored remainder
    assert restored.remainder == whole.remainder == 10 % 4
    assert (r_base, w_base) == (4, 0)
    assert mx.array_equal(r_kv, w_kv[:, 4:]).item()


def test_loaded_composite_checkpoint_passes_the_structural_check():
    from yunshu_engine.apc_manager import check_loaded_cache

    caches = _layout()
    for entry in caches:
        _feed(entry, 0, 11)
    ids = list(range(11))
    assert check_loaded_cache(ids, caches, template=_layout())
    # a part of the wrong class (a foreign file) is refused
    wrong = [caches[0], CacheList(RotatingKVCache(max_size=8)), caches[2]]
    assert not check_loaded_cache(ids, wrong, template=_layout())
    # an offset that disagrees with the token count is refused
    assert not check_loaded_cache(list(range(12)), caches, template=_layout())


def test_keys_only_window_cache_with_placeholder_values_passes_the_check():
    from yunshu_engine.apc_manager import check_loaded_cache

    entry = RotatingKVCache(max_size=8)
    kv = mx.ones((1, 1, 11, 4), dtype=mx.bfloat16)
    entry.update_and_fetch(
        kv, mx.zeros((1, 1, 11, 0))
    )  # float32 placeholder, as the model passes
    assert entry.values.dtype != entry.keys.dtype
    template = RotatingKVCache(max_size=8)
    assert check_loaded_cache(list(range(11)), [entry], template=[template])
