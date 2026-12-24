"""Undo of rejected draft windows on quantised and nested row caches (B-341).

Seeded fuzz over the generic layer's own window methods (``GenericBatch._open_window`` / ``_commit_window`` /
``_abort_window``): a row's caches take a window of T tokens, a random prefix is kept (or the window is aborted), and
the row must then read exactly what a row that only ever appended the kept tokens reads. Kinds: the lossy
``YUNSHU_KV_PRECISION`` caches (q4, q8, int8) and ``CacheList`` nesting them with a plain and a wrapping sliding cache.
"""

from __future__ import annotations

import random
from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

from mlx_vlm.models import cache as vc  # noqa: E402

from yunshu_engine.kernels.int8_kv import DequantKVCache  # noqa: E402
from yunshu_engine.kernels.quant_kv import QuantRowCache  # noqa: E402
from yunshu_engine.round_driver.generic import GenericBatch  # noqa: E402

D = 64
WINDOW = 8

DIM_POOL = 8

KINDS = {
    "sliding": lambda: [vc.RotatingKVCache(max_size=WINDOW, keep=1)],
    "q4": lambda: [QuantRowCache(4)],
    "q8": lambda: [QuantRowCache(8)],
    "int8": lambda: [DequantKVCache()],
    "list": lambda: [vc.CacheList(vc.KVCache(), vc.KVCache())],
    "list-quant-sliding": lambda: [
        vc.CacheList(QuantRowCache(4), vc.RotatingKVCache(max_size=WINDOW, keep=1))
    ],
    "list-nested-int8": lambda: [
        vc.CacheList(vc.CacheList(DequantKVCache(), vc.KVCache()), QuantRowCache(8))
    ],
}


@pytest.fixture(autouse=True)
def cpu():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous)


def _leaves(caches):
    for c in caches:
        yield from _leaves(c.caches) if isinstance(c, vc.CacheList) else (c,)


def _token(t: int):
    """The key and value of token ``t``: the same whoever appends it; the first channel names the position."""
    key = mx.random.normal((1, 2, 1, D), key=mx.random.key(t)) * 0.5
    return mx.concatenate(
        [mx.full((1, 2, 1, 1), float(t)), key[..., 1:]], axis=-1
    ).astype(mx.bfloat16)


def _append(caches, tokens):
    x = mx.concatenate([_token(t) for t in tokens], axis=2)
    return [c.update_and_fetch(x, -x) for c in _leaves(caches)]


def _seen(fetched, cache):
    """What an attention reads, as bytes; a sliding ring's order is its own, so its entries are sorted."""
    keys, values = fetched
    mx.eval(keys, values)
    rows = [
        (
            bytes(memoryview(keys[:, :, j].astype(mx.float32))),
            bytes(memoryview(values[:, :, j].astype(mx.float32))),
        )
        for j in range(keys.shape[2])
    ]
    if isinstance(cache, vc.RotatingKVCache):
        # plain decode may hold one more slot than the window attends: compare what is inside the window
        rows = sorted(rows[-WINDOW:]) if len(rows) > WINDOW else sorted(rows)
    return rows


def run_case(kind: str, seed: int, *, sabotage: bool = False) -> int:
    rng = random.Random(f"{kind}-{seed}")
    row = SimpleNamespace(cache=KINDS[kind](), n=0, broken=False)
    ref = KINDS[kind]()
    prompt = list(range(rng.randint(2, 70)))  # past a capacity step now and then
    _append(row.cache, prompt)
    _append(ref, prompt)
    row.n = next_token = len(prompt)
    undone = 0
    for w in range(rng.randint(5, 9)):
        T = rng.randint(2, 6)
        window = list(range(next_token, next_token + T))
        next_token += T + 1
        handle = GenericBatch._open_window(None, row, T)
        _append(row.cache, window)
        k = 0 if rng.random() < 0.15 else rng.randint(1, T)
        if k == 0:
            GenericBatch._abort_window(None, row, handle)
        else:
            GenericBatch._commit_window(None, row, handle, window[:k])
        undone += T - k
        assert not row.broken
        kept = window[: max(k - 1, 0) if sabotage and k else k]
        if kept:
            _append(ref, kept)
        nxt = [next_token - 1]
        got, want = _append(row.cache, nxt), _append(ref, nxt)
        for leaf, a, b in zip(_leaves(row.cache), got, want, strict=True):
            assert _seen(a, leaf) == _seen(b, leaf), (
                f"{kind} seed={seed} window={w} T={T} k={k} {type(leaf).__name__}"
            )
        row.n += 1
    return undone


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("kind", KINDS)
def test_an_undone_window_reads_like_plain_decoding(kind, seed):
    assert run_case(kind, seed) > 0, "nothing was ever rejected"


@pytest.mark.parametrize("kind", KINDS)
def test_a_reference_that_drops_a_kept_token_is_caught(kind):
    with pytest.raises(AssertionError):
        for seed in range(5):
            run_case(kind, seed, sabotage=True)


@pytest.mark.parametrize("prefill", [WINDOW - 5, WINDOW - 4, WINDOW - 3])
def test_a_window_that_just_fills_the_sliding_cache_can_be_cut(prefill):
    """mlx-vlm trims a rotating cache only below ``max_size``: a window that ends exactly on it needs a transaction."""
    row = SimpleNamespace(
        cache=[vc.RotatingKVCache(max_size=WINDOW, keep=1)], n=prefill, broken=False
    )
    _append(row.cache, range(prefill))
    T = 4
    handle = GenericBatch._open_window(None, row, T)
    _append(row.cache, range(prefill, prefill + T))
    GenericBatch._commit_window(None, row, handle, [prefill])
    assert int(row.cache[0].offset) == prefill + 1


def test_a_failed_step_marks_a_row_with_pooled_state_broken():
    """DeepSeek-V4 keeps a ring and pools in one CacheList: cut by offset, the pool's open window stayed."""
    ring, pool = vc.RotatingKVCache(max_size=64), vc.PoolingCache(4)
    row = SimpleNamespace(cache=[vc.CacheList(ring, pool)], n=7, broken=False)
    x = mx.zeros((1, 7, DIM_POOL))
    ring.update_and_fetch(mx.zeros((1, 2, 7, D)), mx.zeros((1, 2, 7, D)))
    pool.accumulate_windows(x, x, 0)
    handle = GenericBatch._open_window(None, row, 1)
    ring.update_and_fetch(mx.zeros((1, 2, 1, D)), mx.zeros((1, 2, 1, D)))
    pool.accumulate_windows(x[:, :1], x[:, :1], 7)
    GenericBatch._abort_window(None, row, handle)
    assert row.broken


@pytest.mark.skipif(
    not mx.metal.is_available(), reason="a cut ring runs a Metal kernel on the GPU"
)
@pytest.mark.parametrize("kind", ["list-quant-sliding", "sliding"])
def test_a_cut_ring_reads_like_plain_decoding_on_the_gpu(kind):
    """``commit_rotating_prefix`` is a Metal kernel: the CPU cases above never reach it."""
    mx.set_default_device(mx.gpu)  # the autouse fixture puts the previous device back
    assert sum(run_case(kind, seed) for seed in range(12)) > 0
