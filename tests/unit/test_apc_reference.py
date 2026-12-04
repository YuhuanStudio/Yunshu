"""Reference snapshots: aliasing the row's buffers keeps the prefix intact under in-place appends and replacements, adds no memory, and is declared per cache type."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest
from mlx_vlm.models.cache import ArraysCache, BatchKVCache, KVCache, RotatingKVCache

from yunshu_engine import apc_reference as ref
from yunshu_engine.arch.qwen4.family import qwen4_first_module

language = qwen4_first_module("language")

H, D = 2, 16


def kv(tokens: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    return mx.array(rng.standard_normal((1, H, tokens, D)).astype(np.float32)).astype(
        mx.bfloat16
    )


def filled(cls, tokens: int):
    c = cls()
    c.update_and_fetch(kv(tokens, 1), kv(tokens, 2))
    mx.eval(c.keys, c.values)
    return c


@pytest.mark.parametrize("cls_name", ["KVCache", "QSAKVCache"])
def test_the_prefix_of_a_snapshot_survives_in_place_appends(cls_name):
    cls = KVCache if cls_name == "KVCache" else language.QSAKVCache
    c = filled(cls, 100)
    want = np.array(c.keys[..., :100, :].astype(mx.float32))
    snap = ref.snapshot(c, 100)
    assert snap is not None and snap.offset == 100
    for i in range(5):  # decode appends, some inside the capacity, some growing it
        c.update_and_fetch(kv(40, 10 + i), kv(40, 20 + i))
        mx.eval(c.keys, c.values)
    sealed = ref.seal(snap, 100)
    assert sealed.keys.shape[-2] == 100 and sealed.offset == 100
    assert np.array_equal(np.array(sealed.keys.astype(mx.float32)), want)


def test_a_recurrent_state_alias_keeps_the_value_at_capture():
    c = ArraysCache(size=2)
    c[0] = mx.ones((1, 4, 4))
    c[1] = mx.full((1, 4), 3.0)
    mx.eval(c[0], c[1])
    snap = ref.snapshot(c, 0)
    c[0] = c[0] * 2.0  # the step that follows replaces the array
    mx.eval(c[0])
    assert np.array_equal(np.array(snap.cache[0]), np.ones((1, 4, 4)))
    assert snap.cache is not c.cache  # the list is its own, the arrays are shared


def test_a_reference_snapshot_adds_no_memory_and_a_clone_adds_the_buffer():
    c = filled(KVCache, 4000)
    mx.eval(c.keys, c.values)
    mx.clear_cache()
    base = mx.get_active_memory()
    snap = ref.snapshot(c, 4000)
    sealed = ref.seal(snap, 4000)
    mx.eval(sealed.keys, sealed.values)
    mx.clear_cache()
    after_ref = mx.get_active_memory()
    detached = mx.contiguous(mx.array(c.keys[..., :4000, :]))
    mx.eval(detached)
    mx.clear_cache()
    after_copy = mx.get_active_memory()
    size = int(c.keys[..., :4000, :].nbytes)
    assert after_ref - base < 0.1 * size
    assert after_copy - after_ref >= 0.9 * size


def test_types_declare_whether_they_are_ready_and_why_not():
    assert ref.support_of(KVCache()).ready
    assert ref.support_of(ArraysCache(size=2)).ready
    assert ref.support_of(language.QSAKVCache()).ready  # through KVCache
    ring = ref.support_of(RotatingKVCache(max_size=8))
    assert not ring.ready and "overwritten" in ring.reason
    assert (
        ref.snapshot(RotatingKVCache(max_size=8), 4) is None
    )  # the caller copies as before
    batch = ref.support_of(BatchKVCache([0]))
    assert not batch.ready and batch.reason


def test_an_undeclared_type_is_not_ready_and_named_in_the_census():
    class Odd:
        offset = 0

    assert not ref.support_of(Odd()).ready
    out = ref.census([KVCache(), KVCache(), ArraysCache(size=2), Odd()])
    assert out["KVCache"] == {
        "count": 2,
        "ready": True,
        "reason": out["KVCache"]["reason"],
    }
    assert (
        out["Odd"]["ready"] is False
        and "no reference-snapshot declaration" in out["Odd"]["reason"]
    )
    assert not ref.all_ready([KVCache(), Odd()]) and ref.all_ready(
        [KVCache(), ArraysCache(size=2)]
    )
