"""Native KV reserve preserves bits, offsets and detached APC snapshots."""

import pytest

mx = pytest.importorskip("mlx.core")
from mlx_vlm.models.cache import BatchKVCache, KVCache  # noqa: E402

from yunshu_engine.cache_prefill import reserve_prompt_kv  # noqa: E402


@pytest.mark.parametrize(
    "factory", [KVCache, lambda: BatchKVCache([0])], ids=["native", "singleton-batch"]
)
def test_reservation_preserves_prefix_and_subsequent_updates(factory):
    mx.random.seed(1023)
    base, cand = factory(), factory()
    reserve_prompt_kv([cand], 32768)
    assert cand.keys is None  # head shape is established by the first chunk
    snapshot = None
    for step in range(4):
        k = mx.random.normal((1, 4, 2048, 256)).astype(mx.bfloat16)
        v = mx.random.normal(k.shape).astype(mx.bfloat16)
        expected = base.update_and_fetch(k, v)
        if step:
            reserve_prompt_kv([cand], 32768)
        got = cand.update_and_fetch(k, v)
        mx.eval(expected, got)
        assert base.offset == cand.offset == (step + 1) * 2048
        for a, b in zip(expected, got, strict=True):
            assert mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)).item()
        if step == 0:
            snapshot = tuple(mx.contiguous(mx.array(x)) for x in got)
            mx.eval(snapshot)
        else:
            assert cand.keys.shape[2] == 32768
            for saved, x in zip(snapshot, got, strict=True):
                assert mx.array_equal(saved, x[..., :2048, :]).item()
    backing = cand.keys
    reserve_prompt_kv([cand], 32768)
    assert cand.keys is backing  # later chunks do not grow or copy the backing


def test_other_cache_types_do_not_reserve():
    class Other:
        def prefix_cache_reserve(self, end):
            raise AssertionError(
                "only the native KV cache and family-declared subclasses reserve"
            )

    reserve_prompt_kv([Other()], 32768)


def _qsa_cache_class():
    from yunshu_engine.arch.qwen4.family import qwen4_first_module

    mod = qwen4_first_module("language")
    assert mod is not None, "no Qwen4 language module installed"
    return mod.QSAKVCache


def test_qsa_kv_cache_cold_prefill_grows_once_not_per_span():
    """SPEC-8 Part A: QSAKVCache is a family-declared type (the ``defer_cache_types`` hook), so a
    cold prefill reserves the prompt end and the spans append in place: one reserve pad after the
    first span, not one whole-buffer growth concatenate per span. Before the fix the unreserved
    QSAKVCache grows on every span — the control arm (``base_grew``) proves the assertion has
    teeth; the fixed arm must show ``grew == 1``."""
    QSAKVCache = _qsa_cache_class()
    mx.random.seed(2048)
    end, span, steps = 8192, 2048, 4
    cache, base = QSAKVCache(), QSAKVCache()
    grew = base_grew = 0
    prev_id = base_id = None
    for step in range(steps):
        k = mx.random.normal((1, 2, span, 256)).astype(mx.bfloat16)
        v = mx.random.normal((1, 2, span, 256)).astype(mx.bfloat16)
        expected = base.update_and_fetch(k, v)
        b_id = id(base.keys)
        if step and b_id != base_id:
            base_grew += 1
        base_id = b_id
        if step:
            reserve_prompt_kv([cache], end)
        got = cache.update_and_fetch(k, v)
        c_id = id(cache.keys)
        if step and c_id != prev_id:
            grew += 1
        prev_id = c_id
        mx.eval(expected, got)
        assert cache.offset == base.offset == (step + 1) * span
        for a, b in zip(expected, got, strict=True):
            assert mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)).item()
    assert grew == 1, (
        f"reserved QSAKVCache reallocated {grew} times after the first span"
    )
    assert base_grew == steps - 1, "the unreserved control must grow per span"
    assert cache.keys.shape[2] == end


@pytest.mark.parametrize("padding", [[1], [0, 0]])
def test_padded_or_multirow_batch_not_reserved(padding):
    cache = BatchKVCache(padding)
    x = mx.zeros((len(padding), 4, 64, 256), dtype=mx.bfloat16)
    cache.update_and_fetch(x, x)
    backing = cache.keys
    reserve_prompt_kv([cache], 32768)
    assert cache.keys is backing and cache.keys.shape[2] == 256
