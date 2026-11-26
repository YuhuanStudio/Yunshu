"""Shared helpers of test_block_attn_plain.py (moved to tests/support so other test modules do not import a test module)."""

from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")

from mlx_lm.models import llama  # noqa: E402
from mlx_lm.models.cache import KVCache  # noqa: E402

from yunshu_engine.blocks.linear import row_exact  # noqa: E402
from yunshu_engine.round_driver.batch import KVPlan, Slots  # noqa: E402

LLAMA = dict(
    model_type="llama",
    hidden_size=64,
    num_hidden_layers=1,
    intermediate_size=128,
    num_attention_heads=2,
    num_key_value_heads=1,
    rms_norm_eps=1e-5,
    vocab_size=64,
    max_position_embeddings=512,
    attention_bias=True,
)


@pytest.fixture(autouse=True)
def cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous)


def tiny_attn(seed: int = 0):
    mx.random.seed(seed)
    attn = llama.Model(llama.ModelArgs(**LLAMA)).model.layers[0].self_attn
    mx.eval(attn.parameters())
    return attn


def own_decode(attn, prefix, token):
    """The module's own forward: prefill ``prefix`` [1, n, D] into a KVCache, then decode ``token`` [1, 1, D].
    Returns (output [1, D], the cache's keys [1, HKV, n + 1, D], the cache's values, the keys before the decode)."""
    cache = KVCache()
    attn(prefix, mask="causal", cache=cache)
    k0, v0 = (
        cache.keys[..., : prefix.shape[1], :],
        cache.values[..., : prefix.shape[1], :],
    )
    out = attn(token, mask=None, cache=cache)
    n = prefix.shape[1] + 1
    return out[0], cache.keys[..., :n, :], k0, v0


def run_block(block, attn, rows, tokens, layer=0):
    """Decode one token per row through ``block`` on ragged slots seeded from each row's own prefill.
    ``rows``: prefixes [1, n_r, D]; ``tokens``: [1, 1, D] each. Returns (out [B, D], slots, slot ids)."""
    slots = Slots(layer + 1)
    seeded = []
    for prefix in rows:
        cache = KVCache()
        attn(prefix, mask="causal", cache=cache)
        seeded.append((slots.alloc(), cache, prefix.shape[1]))
    slots.reserve(max(n for _, _, n in seeded) + 2)
    for s, cache, n in seeded:
        slots.write_prefix(layer, s, cache.keys, cache.values, n)
    n0 = [n for _, _, n in seeded]
    plan = KVPlan.make([s for s, _, _ in seeded], n0, 1)
    plan.offsets = mx.array(n0, dtype=mx.int32)
    x = mx.concatenate([t[0] for t in tokens])  # [B, D]
    out = block(x, plan, row_exact, slots)
    mx.eval(out)
    return out, slots, [s for s, _, _ in seeded]


def inputs(n_rows=3, D=64):
    mx.random.seed(7)
    lens = [5, 9, 3][:n_rows]
    prefixes = [mx.random.normal((1, n, D)) for n in lens]
    tokens = [mx.random.normal((1, 1, D)) for _ in lens]
    return prefixes, tokens
