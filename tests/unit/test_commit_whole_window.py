import mlx.core as mx
from mlx_vlm.models.cache import ArraysCache
from mlx_vlm.speculative.cache_state import start_speculative_cache

from yunshu_engine.arch.qwen4.flashnext import commit_whole_window


def _caches():
    cache = ArraysCache(2)
    cache.cache[0] = mx.arange(8, dtype=mx.float32).reshape(1, 2, 4)  # conv window
    cache.cache[1] = mx.ones((1, 3, 3))  # recurrent state
    return cache


def _run(width, fast):
    cache = _caches()
    txn = start_speculative_cache([cache], width)
    source = mx.arange(8 * (width + 1), dtype=mx.float32).reshape(1, width + 1, 8)
    cache.update_window(0, source[..., :4].reshape(1, width + 1, 4)[:, :, :4], 1)
    final = mx.full((1, 3, 3), 7.0)
    inter = None if width == 1 else mx.zeros((1, width - 1, 3, 3))
    cache.record_speculative_states(1, inter, final)
    cache.cache[1] = final
    if fast:
        assert commit_whole_window(txn)
        assert not txn.active
    else:
        txn.commit(width)
    return cache


def test_whole_window_commit_matches_generic():
    for width in (1, 3):
        a, b = _run(width, True), _run(width, False)
        for x, y in zip(a.cache, b.cache, strict=True):
            assert mx.array_equal(x, y).item()
        assert a._speculation is None and b._speculation is None
        assert a._left_padding_advance == b._left_padding_advance


def test_refuses_inactive_transaction():
    cache = _caches()
    txn = start_speculative_cache([cache], 1)
    txn.abort()
    assert not commit_whole_window(txn)
