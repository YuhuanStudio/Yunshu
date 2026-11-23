"""mla_attention block: DeepSeek-V3 / GLM-5 multi-head latent attention over ragged slot latent KV (CPU, float32).

Pinned: the block registers under ("attention", "mla_attention"); a row's output through the block equals the module's
own L == 1 forward bit for bit, alone and in a 3-row batch (row invariance); the key written to the slot equals the
module's own cache key; a multi-token window equals token-by-token decode; and the root cause of the glm5 APC hit !=
cold defect (the module picks absorbed vs materialized MLA by query count and cache length)."""

from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

from yunshu_engine.blocks import registry  # noqa: E402
from yunshu_engine.blocks.linear import row_exact  # noqa: E402
from yunshu_engine.round_driver.batch import KVPlan, Slots  # noqa: E402


@pytest.fixture(autouse=True)
def cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous)


ARGS = dict(
    hidden_size=64,
    num_attention_heads=4,
    kv_lora_rank=32,
    q_lora_rank=48,
    qk_rope_head_dim=16,
    qk_nope_head_dim=24,
    v_head_dim=24,
    max_position_embeddings=512,
)


def tiny_attention(seed: int = 0):
    from mlx_lm.models import deepseek_v3

    mx.random.seed(seed)
    attn = deepseek_v3.DeepseekV3Attention(deepseek_v3.ModelArgs(**ARGS))
    mx.eval(attn.parameters())
    return attn


def prefilled(attn, n: int, seed: int):
    """The module's own cache after an ``n``-token prefill through its own forward."""
    from mlx_lm.models.cache import KVCache

    mx.random.seed(seed)
    x = mx.random.normal((1, n, ARGS["hidden_size"]))
    cache = KVCache()
    attn(x, mask=mx.tril(mx.ones((n, n), dtype=mx.bool_)), cache=cache)
    mx.eval(cache.keys, cache.values)
    return cache


def own_step(attn, cache, x):
    """The module's own one-token decode forward (L == 1) on ``x`` [1, 1, D]; appends to ``cache``."""
    out = attn(x, mask=None, cache=cache)
    mx.eval(out)
    return out


def fill_slots(slots, i, slot, cache, n):
    """Write a row's first ``n`` latent keys (latent + rope part, one buffer) into slot ``slot``."""
    row = mx.concatenate([cache.keys[:, :, :n, :], cache.values[:, :, :n, :]], axis=-1)
    slots._buf(i, row)
    slots.k[i][slot : slot + 1, :, :n, :] = row
    mx.eval(slots.k[i])


def make_slots(n_rows: int, cap: int = 64):
    slots = Slots(1)
    for _ in range(n_rows):
        slots.alloc()
    slots.reserve(cap)
    return slots


def run_block(block, attn, caches, ns, xs, slots, T=1):
    """Decode ``T`` tokens per row through the block; ``caches``/``ns`` per row, ``xs`` [B, T, D]."""
    B = len(caches)
    for b, (cache, n) in enumerate(zip(caches, ns, strict=True)):
        fill_slots(slots, 0, b, cache, n)
    plan = KVPlan.make(list(range(B)), list(ns), T)
    plan.offsets = mx.array([int(n) for n in ns], dtype=mx.int32)
    out = block(xs.reshape(B * T, -1), plan, row_exact, slots)
    mx.eval(out)
    return out, plan


def test_registered_with_the_latent_kv_spec():
    cls = registry.get("attention", "mla_attention")
    assert cls is not None and cls.kind == "mla_attention"
    assert cls.invariance.split_invariant is False
    assert set(cls.invariance.needs) == {
        "row_count_invariant_embed_q",
        "row_count_invariant_unembed_out",
    }
    block = registry.bind("attention", "mla_attention", tiny_attention(), None, 0)
    spec = block.kv_spec()
    assert spec.kind == "mla_latent" and spec.latent_dim == 32 + 16


def test_single_row_bits_equal_the_modules_own_forward():
    attn = tiny_attention()
    block = registry.bind("attention", "mla_attention", attn, None, 0)
    cache = prefilled(attn, 11, seed=1)
    mx.random.seed(5)
    x = mx.random.normal((1, 1, ARGS["hidden_size"]))
    slots = make_slots(1)
    out, _ = run_block(block, attn, [cache], [11], x, slots)
    ref = own_step(attn, cache, x)
    assert mx.array_equal(out, ref.reshape(1, -1)).item()
    # the key the block wrote at position 11 is the module's own cache key
    written = slots.k[0][0:1, :, 11:12, :]
    own = mx.concatenate([cache.keys[:, :, 11:12, :], cache.values[:, :, 11:12, :]], -1)
    assert mx.array_equal(written, own).item()


def test_row_bits_do_not_depend_on_the_other_rows():
    attn = tiny_attention()
    block = registry.bind("attention", "mla_attention", attn, None, 0)
    ns = [7, 13, 20]
    caches = [prefilled(attn, n, seed=10 + n) for n in ns]
    mx.random.seed(6)
    xs = mx.random.normal((3, 1, ARGS["hidden_size"]))
    out, _ = run_block(block, attn, caches, ns, xs, make_slots(3))
    for b in range(3):
        ref = own_step(attn, prefilled(attn, ns[b], seed=10 + ns[b]), xs[b : b + 1])
        assert mx.array_equal(out[b : b + 1], ref.reshape(1, -1)).item(), b


def test_a_window_equals_token_by_token_decode():
    attn = tiny_attention()
    block = registry.bind("attention", "mla_attention", attn, None, 0)
    cache = prefilled(attn, 9, seed=3)
    ref_cache = prefilled(attn, 9, seed=3)
    mx.random.seed(8)
    xs = mx.random.normal((1, 3, ARGS["hidden_size"]))
    out, _ = run_block(block, attn, [cache], [9], xs, make_slots(1), T=3)
    refs = [
        own_step(attn, ref_cache, xs[:, j : j + 1]).reshape(1, -1) for j in range(3)
    ]
    assert mx.array_equal(out, mx.concatenate(refs)).item()


def test_selected_keys_come_from_the_indexed_kv_block(monkeypatch):
    """When a ``mla_latent_indexed`` block is registered and the module has an indexer, its selection limits the keys."""
    attn = tiny_attention()
    attn.indexer = object()  # a sparse layer
    seen = {}

    class FakeIndexed:
        kind = "mla_latent_indexed"

        @classmethod
        def bind(cls, module, cfg, index=0):
            return cls()

        def __call__(self, x, spans, lane, cache, qr=None):
            seen["called"] = True
            return mx.array(
                [[0, 1, 2, 3]] * (len(spans.slots) * spans.T), dtype=mx.int32
            )

    from yunshu_engine.blocks.attn_mla import MLAAttention

    real_get = registry.get
    monkeypatch.setattr(
        registry,
        "get",
        lambda block, kind: (
            FakeIndexed if kind == "mla_latent_indexed" else real_get(block, kind)
        ),
    )

    block = MLAAttention.bind(attn, None, 0)
    cache = prefilled(attn, 9, seed=3)
    mx.random.seed(9)
    x = mx.random.normal((1, 1, ARGS["hidden_size"]))
    out, _ = run_block(block, attn, [cache], [9], x, make_slots(1))
    assert seen.get("called")
    monkeypatch.undo()
    attn.indexer = None  # the same layer without a sparse indexer: dense attention
    dense_out, _ = run_block(
        MLAAttention.bind(attn, None, 0), attn, [cache], [9], x, make_slots(1)
    )
    assert not mx.array_equal(out, dense_out).item()  # 4 of 10 keys changed the result


def test_root_cause_form_choice_depends_on_query_count_and_cache_length():
    """glm5 APC hit != cold: ``max_absorbed_queries`` picks absorbed (fold embed_q into the query) or materialized
    (expand K and V) MLA from the call's query count L and cache length T. A cold prefill (T == L) and a cache-hit suffix
    (L << T) of the same prompt take different forms."""
    mla = pytest.importorskip("mlx_vlm.models.mla")
    r, nope, v = 512, 192, 256  # GLM-5 head geometry
    bound = mla.max_absorbed_queries(
        r, nope, v, 1000
    )  # cache length 1000 after the update
    assert bound <= 1000  # cold prefill, L == T == 1000: materialized
    assert bound > 100  # hit with a 100-token suffix on the same 1000 keys: absorbed


def test_root_cause_forms_differ_in_bits_not_in_value():
    attn = tiny_attention()
    mx.random.seed(2)
    q = mx.random.normal((1, 4, 1, ARGS["qk_nope_head_dim"]))
    lat = mx.random.normal((1, 1, 40, ARGS["kv_lora_rank"]))
    absorbed = attn.unembed_out(
        mx.fast.scaled_dot_product_attention(
            attn.embed_q(q), lat, lat, scale=attn.scale, mask=None
        )
    )
    k = attn.embed_q(lat, transpose=False)
    v = attn.unembed_out(lat)
    material = mx.fast.scaled_dot_product_attention(
        q, k, v, scale=attn.scale, mask=None
    )
    mx.eval(absorbed, material)
    assert mx.allclose(absorbed, material, atol=1e-4).item()
    assert not mx.array_equal(absorbed, material).item()


def test_quantized_multilinear_row_count_dependence_probe():
    """Stock embed_q over [B, H, 1, d] vs one row at a time: the block's per-row call is the one-row arithmetic."""
    from mlx_lm.models.mla import MultiLinear

    q_ml = MultiLinear(64, 32, 4)
    qm = q_ml.to_quantized(group_size=32, bits=4)
    mx.random.seed(4)
    x = mx.random.normal((5, 4, 1, 64))
    whole = qm(x)
    per_row = mx.concatenate([qm(x[b : b + 1]) for b in range(5)])
    mx.eval(whole, per_row)
    assert mx.allclose(whole, per_row, atol=1e-3).item()
