"""Interior checkpoint capture: a prompt whose last APC checkpoint lies a few rows before its end runs as one span."""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import pytest

pytest.importorskip("mlx_vlm")

from mlx_vlm.models.cache import ArraysCache, KVCache  # noqa: E402

from yunshu_engine.blocks import rewind, span  # noqa: E402
from yunshu_engine.round_driver.driver import RoundDriver  # noqa: E402


def _row(n: int, ckpts: list[int], inline_at: int = 0):
    return SimpleNamespace(
        req=SimpleNamespace(ids=list(range(n))), ckpts=ckpts, inline_at=inline_at
    )


def test_cut_skips_the_inline_checkpoint_only():
    def atom(_p):
        return 4096

    assert span.cut(_row(1096, [1088]), 0, atom, tail=False) == 1088
    assert span.cut(_row(1096, [1088], 1088), 0, atom, tail=False) == 1096
    # an earlier checkpoint still cuts
    assert span.cut(_row(4200, [512, 4160], 4160), 0, atom, tail=False) == 512


def test_window_hook_records_the_window_before_the_tail_rows():
    assert rewind.install()
    try:
        cache = ArraysCache(size=3)
        source = mx.arange(2 * 20 * 4, dtype=mx.float32).reshape(2, 20, 4)[:1]
        with span.rewind_scope(8):
            state = cache.update_window(2, source, 3)
        got = span.take_rewind(cache)
        assert mx.array_equal(state, source[:, -3:]).item()
        assert mx.array_equal(got[2], source[:, 20 - 8 - 3 : 20 - 8]).item()
        cache.update_window(2, source, 3)  # no scope: nothing recorded
        assert span.take_rewind(cache) == {}
        with span.rewind_scope(
            19
        ):  # a source too short for the window: the slot stays unrecorded
            cache.update_window(2, source, 3)
        assert 2 not in span.take_rewind(cache)
    finally:
        rewind.uninstall()


def _kv(n: int) -> KVCache:
    c = KVCache()
    c.update_and_fetch(mx.ones((1, 2, n, 4)), mx.ones((1, 2, n, 4)))
    return c


def _driver(row_cache):
    fake = SimpleNamespace(layer=SimpleNamespace(apc_view=lambda c: c))
    row = SimpleNamespace(
        cache=row_cache, mtp_cache=None, req=SimpleNamespace(ids=list(range(1096)))
    )
    return fake, row


def test_inline_caches_trim_kv_and_take_the_recorded_slots():
    arrays = ArraysCache(size=2)
    arrays.cache = [mx.zeros((1, 3, 4)), mx.zeros((1, 2, 4, 4))]
    span.record_rewind(arrays, 0, mx.ones((1, 3, 4)))
    span.record_rewind(arrays, 1, mx.full((1, 2, 4, 4), 2.0))
    fake, row = _driver([arrays, _kv(1096)])
    out = RoundDriver._inline_caches(fake, row, 1088)
    assert out is not None
    assert float(out[0].cache[0].max()) == 1.0 and float(out[0].cache[1].max()) == 2.0
    assert int(out[1].offset) == 1088
    assert span.take_rewind(arrays) == {}  # taken
    assert float(arrays.cache[0].max()) == 0.0  # the live cache is untouched


def test_inline_caches_refuse_a_missing_slot():
    arrays = ArraysCache(size=2)
    arrays.cache = [mx.zeros((1, 3, 4)), mx.zeros((1, 2, 4, 4))]
    span.record_rewind(
        arrays, 0, mx.ones((1, 3, 4))
    )  # the recurrent slot was not recorded
    fake, row = _driver([arrays, _kv(1096)])
    assert RoundDriver._inline_caches(fake, row, 1088) is None


def test_every_family_adapter_captures_inline_or_says_why():
    from yunshu_engine.arch.dense import adapter as dense
    from yunshu_engine.arch.generic import adapter as generic
    from yunshu_engine.arch.qwen4 import adapter as qwen4
    from yunshu_engine.arch.qwen35 import adapter as qwen35

    for mod in (dense, generic, qwen4, qwen35):
        a = mod.ADAPTER
        assert a.inline_tail or a.inline_tail_why, a.name
        assert not (a.inline_tail and a.inline_tail_why), a.name
