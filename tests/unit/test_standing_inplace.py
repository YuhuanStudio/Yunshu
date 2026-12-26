"""The standing hand-over gives a finished row's own K/V to its follow-up: no second copy, offsets of its own."""

import mlx.core as mx
import pytest
from mlx_vlm.models.cache import ArraysCache, KVCache

from yunshu_engine.batch_runner import _own_row


def _kv(kind=KVCache, rows=1, n=40, cap=None):
    cache = kind()
    shape = (rows, 2, cap or n, 4)
    cache.keys = mx.random.normal(shape)
    cache.values = mx.random.normal(shape)
    cache.offset = n
    mx.eval(cache.keys, cache.values)
    return cache


def _qsa():
    return pytest.importorskip("mlx_vlm.models.qwen4_exp.language").QSAKVCache


@pytest.mark.parametrize("cap", [None, 256])
@pytest.mark.parametrize("kind", ["plain", "qsa"])
def test_the_rows_own_arrays_are_handed_over(kind, cap):
    cache = _kv(KVCache if kind == "plain" else _qsa(), cap=cap)
    if kind == "qsa":
        cache.index_keys = mx.ones((1, 3, 4))
        cache.index_position_ids = mx.zeros((3, 1, 3))
    recurrent = ArraysCache(2)
    recurrent.cache = [mx.ones((1, 4)), mx.zeros((1, 2, 4))]
    rows = _own_row([cache, recurrent])
    got = rows[0]
    assert got is not cache and type(got) is type(cache)
    assert got.keys is cache.keys and got.values is cache.values  # nothing was copied
    assert got.offset == cache.offset
    # every attribute but the offset is the very object (the indexer patch another test may install turns some into
    # properties over hidden buffers: those buffers are shared too)
    assert all(vars(got)[k] is v for k, v in vars(cache).items() if k != "offset")
    assert mx.array_equal(rows[1].cache[0], recurrent.cache[0]).item()


@pytest.mark.parametrize("kind", ["plain", "qsa"])
def test_the_follow_up_does_not_reach_back(kind):
    """It appends and it trims; whoever still holds the old cache object sees neither its offset nor its arrays move."""
    cache = _kv(KVCache if kind == "plain" else _qsa())
    keys, before = cache.keys, mx.array(cache.keys)
    mx.eval(before)
    got = _own_row([cache])[0]
    got.update_and_fetch(mx.zeros((1, 2, 8, 4)), mx.zeros((1, 2, 8, 4)))
    mx.eval(got.keys)
    assert got.offset == 48 and cache.offset == 40 and cache.keys is keys
    assert mx.array_equal(cache.keys, before).item()


@pytest.mark.parametrize("layout", ["two rows", "quantized", "empty"])
def test_another_layout_is_left_to_the_row_snapshot(layout):
    from mlx_vlm.models.cache import QuantizedKVCache

    cache = {
        "two rows": lambda: _kv(rows=2),
        "quantized": QuantizedKVCache,
        "empty": KVCache,
    }[layout]()
    assert _own_row([cache]) is None


@pytest.mark.parametrize("fails", [False, True], ids=["evaluated", "raises"])
def test_the_held_reply_is_evaluated_after_its_tokens_and_dropped_if_that_fails(
    monkeypatch, fails
):
    """H145 S1: an evaluation that raises must not leave a broken reply in the slot."""
    from yunshu_engine import batch_runner as br

    runner = br.BatchRunner.__new__(br.BatchRunner)
    cache = _kv()
    runner._decode_pending = (None, None, [cache], None)
    runner._eval_due = True
    runner._saw = lambda exc: None
    asked = []

    def evaluate(*arrays):
        asked.append(len(arrays))
        if fails:
            raise RuntimeError("device")

    monkeypatch.setattr(br.mx, "async_eval", evaluate)
    runner._eval_held_reply()
    assert asked == [2]
    assert ("_decode_pending" in runner.__dict__) is not fails
    runner._eval_held_reply()  # once: nothing is due any more
    assert asked == [2]
