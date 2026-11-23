"""The sparse indexer block (``mla_latent_indexed``) against the upstream Indexer class on a tiny random module."""

from types import SimpleNamespace

import mlx.core as mx
import pytest
from mlx_lm.models.cache import KVCache
from mlx_vlm.models.deepseek_v32.language import Indexer

from yunshu_engine.blocks import registry
from yunshu_engine.round_driver.batch import KVPlan, Slots


@pytest.fixture(autouse=True)
def cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous)


D, QR, TOPK = 32, 16, 4


def tiny_indexer(seed: int = 0):
    args = SimpleNamespace(
        hidden_size=D,
        index_n_heads=3,
        index_head_dim=16,
        qk_rope_head_dim=8,
        index_topk=TOPK,
        q_lora_rank=QR,
        rope_theta=10000.0,
        max_position_embeddings=512,
        rope_scaling=None,
    )
    mx.random.seed(seed)
    m = Indexer(args)
    mx.eval(m.parameters())
    return m


def lane(module, x):
    """Row-exact linear: every row alone (what blocks/linear.py guarantees on the device)."""
    return mx.concatenate([module(x[i : i + 1]) for i in range(x.shape[0])])


def prefill(m, n, seed):
    mx.random.seed(seed)
    x = mx.random.normal((1, n, D))
    qr = mx.random.normal((1, n, QR))
    cache = KVCache()
    m(x, qr, None, cache=cache)
    mx.eval(cache.keys)
    return cache


def into_slots(caches):
    slots = Slots(1)
    ids = []
    for c in caches:
        s = slots.alloc()
        slots.reserve(c.offset + 8)
        n = c.offset
        slots._buf(0, c.keys)
        slots.write_prefix(0, s, c.keys, c.keys, n)
        ids.append(s)
    return slots, ids


def step(seed, T):
    mx.random.seed(seed)
    return mx.random.normal((T, D)), mx.random.normal((T, QR))


def reference(m, cache, x, qr, T):
    mask = None
    if T > 1:
        n = cache.offset
        pos = mx.arange(n + T)
        mask = (pos[None, :] <= (n + mx.arange(T))[:, None])[None, None]
    out = m(x[None], qr[None], mask, cache=cache)
    mx.eval(cache.keys)
    return out


def test_registered_kind():
    cls = registry.get("kv", "mla_latent_indexed")
    assert cls is not None and cls.kind == "mla_latent_indexed"


@pytest.mark.parametrize("lens", [[12], [12, 9, 20]])
def test_rows_match_the_module_and_are_row_invariant(lens):
    m = tiny_indexer()
    caches = [prefill(m, n, 10 + i) for i, n in enumerate(lens)]
    refs = []
    for i, n in enumerate(lens):
        c2 = prefill(m, n, 10 + i)
        x, qr = step(100 + i, 1)
        refs.append((reference(m, c2, x, qr, 1), c2, x, qr))
    slots, ids = into_slots(caches)
    plan = KVPlan.make(ids, lens, 1)
    x = mx.concatenate([r[2] for r in refs])
    qr = mx.concatenate([r[3] for r in refs])
    block = registry.bind("kv", "mla_latent_indexed", m, None, 0)
    out = block(x, plan, lane, slots, qr=qr)
    assert out.dtype == mx.int32 and out.shape == (len(lens), TOPK)
    for b, (ref, c2, _, _) in enumerate(refs):
        assert mx.array_equal(out[b], ref.reshape(TOPK).astype(mx.int32)).item()
        n = lens[b]
        key = slots.k[0][ids[b] : ids[b] + 1, :, n : n + 1, :]
        assert mx.array_equal(key, c2.keys[:, :, n : n + 1, :]).item()
    # alone, the same row gives the same bits
    one_slots, one_ids = into_slots([prefill(m, lens[0], 10)])
    solo = block(x[:1], KVPlan.make(one_ids, lens[:1], 1), lane, one_slots, qr=qr[:1])
    assert mx.array_equal(solo[0], out[0]).item()


def test_window_matches_causal_module_as_sets():
    m = tiny_indexer()
    n, T = 12, 3
    x, qr = step(7, T)
    ref = reference(m, prefill(m, n, 3), x, qr, T).reshape(T, TOPK)
    slots, ids = into_slots([prefill(m, n, 3)])
    out = registry.bind("kv", "mla_latent_indexed", m, None, 0)(
        x, KVPlan.make(ids, [n], T), lane, slots, qr=qr
    )
    for j in range(T):
        assert sorted(out[j].tolist()) == sorted(ref[j].tolist())


def test_short_rows_return_all_valid_positions_padded():
    m = tiny_indexer()
    n = 2  # n + 1 = 3 visible keys < TOPK
    slots, ids = into_slots([prefill(m, n, 5)])
    x, qr = step(8, 1)
    out = registry.bind("kv", "mla_latent_indexed", m, None, 0)(
        x, KVPlan.make(ids, [n], 1), lane, slots, qr=qr
    )
    assert out.tolist() == [[0, 1, 2, -1]]


def test_causal_never_selects_beyond_the_row():
    m = tiny_indexer()
    n, T = 10, 3
    slots, ids = into_slots([prefill(m, n, 6)])
    x, qr = step(9, T)
    out = registry.bind("kv", "mla_latent_indexed", m, None, 0)(
        x, KVPlan.make(ids, [n], T), lane, slots, qr=qr
    )
    for j in range(T):
        assert max(out[j].tolist()) <= n + j
