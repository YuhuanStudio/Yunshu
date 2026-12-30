"""B-430: turn-two suffix prefill consumes decoded values at the restored position.

The codec here is the production codec's CPU op-graph definition. These tests
prove host/cache boundary behavior; they make no claim about Metal attention.
"""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import pytest
from mlx_vlm.models.cache import ArraysCache, KVCache

from tests.support.driver_layers import layer
from tests.support.round_driver_dense_support import tiny_dense
from yunshu_engine.apc_manager import YunshuAPCManager
from yunshu_engine.kernels import int8_kv, ragged_attention
from yunshu_engine.round_driver.driver import Request, RoundDriver


@pytest.fixture(autouse=True)
def cpu_codec(monkeypatch):
    def pair(k, v):
        kq, ks = ragged_attention.quantize_kv_reference(k.astype(mx.bfloat16))
        vq, vs = ragged_attention.quantize_kv_reference(v.astype(mx.bfloat16))
        return kq, ks, vq, vs

    monkeypatch.setattr(int8_kv, "quantize_kv_pair", pair)


def _cache(k, v):
    c = KVCache()
    c.update_and_fetch(k, v)
    return c


def test_one_prefix_position_and_one_suffix_position_expose_the_raw_code_error():
    # A single token/group suffices: max(abs(.5)) /127 is the value scale,
    # so every stored value is the int8 code127, not the real value .5.
    prefix = mx.full((1, 1, 1, 32), 0.5, dtype=mx.bfloat16)
    zero = mx.zeros_like(prefix)
    quantized = int8_kv.Int8KVCache.from_kv(_cache(zero, prefix))
    decoded = int8_kv.to_bf16_cache(quantized)
    assert quantized.offset == decoded.offset == 1
    _, raw_values = quantized.update_and_fetch(zero, zero)
    _, real_values = decoded.update_and_fetch(zero, zero)
    assert quantized.offset == decoded.offset == 2
    # Zero queries/keys make attention uniform: the bad prefill attends127
    # and0, whereas the decoded reference attends.5 and0.
    wrong = mx.mean(raw_values.astype(mx.float32), axis=2)
    right = mx.mean(real_values.astype(mx.float32), axis=2)
    assert mx.all(wrong == 63.5).item()
    assert mx.all(right == 0.25).item()
    assert float(mx.max(mx.abs(wrong - right))) == 63.25


@pytest.mark.parametrize("kind", ["generic", "dense"])
def test_actual_driver_restores_int8_standing_values_before_suffix_prefill(kind):
    model = tiny_dense(seed=3)
    model.set_dtype(mx.bfloat16)
    lm = model.language_model
    ids, suffix = [1], [2]
    original = lm.make_cache()
    lm(mx.array([ids]), cache=original)
    quantized = [int8_kv.Int8KVCache.from_kv(c) for c in original]
    expected = [int8_kv.to_bf16_cache(c) for c in quantized]
    manager = YunshuAPCManager(
        num_blocks=8, block_size=16, overrides={"memory_max_gb": 1}
    )
    manager._memory_headroom = lambda: 64 << 30
    driver = RoundDriver(
        model,
        layer=layer(kind, lm),
        stop_tokens=set(),
        chunk=8,
        kv_format="int8",
        apc=manager,
    )
    salt = driver.apc_salt(0, False, False)
    manager.coordinator(lm).offer_standing(ids, quantized, extra_hash=salt)
    try:
        request = Request(
            ids + suffix,
            1,
            handle=0,
            cache_store=False,
            prompt_kwargs={
                "inputs_embeds": lm.model.embed_tokens(mx.array([ids + suffix]))
            },
        )
        assert driver.add(request) == 1
        row = driver.rows[0]
        assert row.done == row.hit == 1
        assert len(row.cache) == len(quantized)
        for got, want, q in zip(row.cache, expected, quantized, strict=True):
            assert type(got) is KVCache
            assert got.offset == want.offset == q.offset == 1
            assert got.keys.dtype == got.values.dtype == mx.bfloat16
            assert mx.array_equal(got.keys, want.keys).item()
            assert mx.array_equal(got.values, want.values).item()
        got = lm(mx.array([suffix]), cache=row.cache).logits
        reference = lm(mx.array([suffix]), cache=expected).logits
        assert mx.array_equal(got, reference).item()
        assert all(c.offset == 2 for c in row.cache)
        assert all(c.offset == 1 for c in quantized)
    finally:
        driver.remove(0)
        manager.close()


def test_dflash_quantization_and_restore_preserve_the_recurrent_state():
    from yunshu_engine.arch.qwen35.dflash import DFlashBatch

    recurrent = ArraysCache(2)
    recurrent.cache = [mx.full((1, 2, 4), 0.75), mx.full((1, 2, 4, 4), -0.5)]
    k = mx.arange(32).reshape(1, 1, 1, 32).astype(mx.bfloat16) / 32
    original = _cache(k, -k)
    caches = [recurrent, original]
    DFlashBatch._quantize_cache(caches)
    assert caches[0] is recurrent and type(caches[1]) is int8_kv.Int8KVCache
    warm = [int8_kv.to_bf16_cache(c) if int8_kv.is_int8_cache(c) else c for c in caches]
    assert warm[0] is recurrent
    assert all(
        mx.array_equal(a, b).item()
        for a, b in zip(warm[0].state, recurrent.state, strict=True)
    )
    assert warm[1].offset == original.offset == 1
    decoded_k, decoded_v = caches[1].dequantized(1)
    assert mx.array_equal(warm[1].keys, decoded_k).item()
    assert mx.array_equal(warm[1].values, decoded_v).item()


def test_quantized_decode_history_is_not_a_cold_bf16_checkpoint(request):
    """Two fixed tokens suffice to change a downstream recurrent state.

    No token choices or prefill grouping differ: both paths feed one token at
    a time. Quantized attention in layer1 changes layer2's recurrent state,
    so dequantizing KV at restore cannot recover a cold bf16 prefix.
    """
    from mlx_vlm.models.qwen3_5.config import TextConfig
    from mlx_vlm.models.qwen3_5.language import LanguageModel

    mx.random.seed(11)
    lm = LanguageModel(
        TextConfig(
            model_type="qwen3_5",
            hidden_size=64,
            intermediate_size=128,
            linear_num_value_heads=2,
            linear_num_key_heads=1,
            linear_key_head_dim=32,
            linear_value_head_dim=32,
            linear_conv_kernel_dim=4,
            num_hidden_layers=4,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=32,
            rms_norm_eps=1e-6,
            vocab_size=64,
            max_position_embeddings=128,
            full_attention_interval=2,
            tie_word_embeddings=False,
            rope_parameters={
                "type": "default",
                "mrope_section": [4, 4, 8],
                "rope_theta": 100000,
                "partial_rotary_factor": 1.0,
            },
        ),
        SimpleNamespace(
            vision_config=SimpleNamespace(spatial_merge_size=2),
            image_token_id=60,
            video_token_id=61,
            vision_start_token_id=62,
        ),
    )
    lm.set_dtype(mx.bfloat16)
    lm.eval()
    mx.eval(lm.parameters())
    exact, quantized = lm.make_cache(), lm.make_cache()
    for caches in (exact, quantized):
        lm(mx.array([[1]]), cache=caches)
    quantized = [
        int8_kv.DequantKVCache.from_kv(c) if type(c) is KVCache else c
        for c in quantized
    ]
    lm(mx.array([[2]]), cache=exact)
    lm(mx.array([[2]]), cache=quantized)
    assert all(c.offset == 2 for c in quantized if isinstance(c, KVCache))
    assert all(c.offset == 2 for c in exact if isinstance(c, KVCache))
    # The first recurrent layer precedes quantized attention; it is unchanged.
    assert all(
        mx.array_equal(a, b).item()
        for a, b in zip(exact[0].state, quantized[0].state, strict=True)
    )
    # The next recurrent layer observes its changed hidden state.
    state_error = max(
        float(mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))))
        for a, b in zip(exact[2].state, quantized[2].state, strict=True)
    )
    assert state_error > 0
    request.node.user_properties.append(("recurrent_state_max_abs", state_error))
    warm = [
        int8_kv.to_bf16_cache(c)
        if int8_kv.is_int8_cache(c)
        else type(c).from_state(list(c.state), c.meta_state)
        for c in quantized
    ]
    reference = [type(c).from_state(list(c.state), c.meta_state) for c in warm]
    got = lm(mx.array([[3]]), cache=warm).logits
    same_history = lm(mx.array([[3]]), cache=reference).logits
    bf16_history = lm(mx.array([[3]]), cache=exact).logits
    assert mx.array_equal(got, same_history).item()
    logits_error = float(
        mx.max(mx.abs(got.astype(mx.float32) - bf16_history.astype(mx.float32)))
    )
    assert logits_error > 0
    request.node.user_properties.append(("suffix_logit_max_abs", logits_error))
