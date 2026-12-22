"""Real prompt-cache cells for ownership tests: every cache class a served family keeps, what a decode step does to each,
and the logical content (bytes, offsets, state lists) its holder reads.

A stand-in object lacks the property these tests are about: a mutable state list a shallow copy shares, an array object an
in-place write rebinds for everyone who holds it. Only the classes the engine serves appear here."""

from __future__ import annotations

from typing import Any

import mlx.core as mx
import numpy as np
from mlx_vlm.models.cache import (
    ArraysCache,
    CacheList,
    ChunkedKVCache,
    KVCache,
    PoolingCache,
    RotatingKVCache,
)

N = 32  # tokens every cell holds at the hand-over
ROOM = 24  # spare rows of the "spare" kinds: more than any step below appends
HEADS, DIM = 2, 64  # 64: the group size the int8 / qN rows need
QSA_BLOCK = 4


def rows(n: int, seed: int, dim: int = DIM, heads: int = HEADS):
    """K (or V) rows whose every value depends on ``seed`` and the position."""
    a = np.arange(heads * n * dim, dtype=np.float32).reshape(1, heads, n, dim)
    return mx.array((a % 97) / 16.0 + seed).astype(mx.bfloat16)


def _flat_rows(n: int, seed: int, dim: int = 8):
    a = np.arange(n * dim, dtype=np.float32).reshape(1, n, dim)
    return mx.array((a % 89) / 8.0 + seed).astype(mx.bfloat16)


# ---- factories -----------------------------------------------------------------------------------------------------


def _kv(cls=KVCache, spare: int = 0):
    c = cls()
    k, v = rows(N, 1), rows(N, 2)
    if spare:
        pad = mx.zeros((1, HEADS, spare, DIM), k.dtype)
        k, v = mx.concatenate([k, pad], 2), mx.concatenate([v, pad], 2)
    c.keys, c.values, c.offset = k, v, N
    return c


def _arrays():
    c = ArraysCache(
        2
    )  # a row carries no left_padding / lengths: those belong to padded batches
    c.cache = [_flat_rows(4, 3), _flat_rows(2, 4)]
    return c


def _ring(wrapped: bool):
    size = 16 if wrapped else 4 * N
    c = RotatingKVCache(max_size=size)
    for i in range(N):
        c.update_and_fetch(rows(1, 1 + i), rows(1, 2 + i))
    return c


def _qsa(spare: int = 0, tail: int = 0, shared: bool = False):
    from mlx_vlm.models.qwen4_exp.language import QSAKVCache

    c = _kv(QSAKVCache, spare)
    c.update_indexer(_flat_rows(N, 5), mx.arange(N, dtype=mx.int64)[None])
    c.index_block_keys = rows(N // QSA_BLOCK, 6, dim=8, heads=1)
    c.index_block_ratio = QSA_BLOCK
    if shared:
        c = c.restore_shared(tail_hint=ROOM)
    for i in range(tail):
        decode_step(c, 50 + i)
    return c


def _pooling():
    c = PoolingCache(ratio=4)
    kv, gate, _ = c.accumulate_windows(_flat_rows(N - 2, 7), _flat_rows(N - 2, 8), 0)
    c.update_and_fetch(kv[:, ::4])
    return c


def _chunked():
    c = ChunkedKVCache(chunk_size=4 * N)
    c.update_and_fetch(rows(N, 1), rows(N, 2))
    return c


def _hyv4(spare: int = 0):
    from mlx_vlm.models.hy_v4.cache import HyV4KVCache

    return _kv(HyV4KVCache, spare)


def _latent():
    from mlx_vlm.models.mistral_large4.language import LatentCache

    c = LatentCache()
    c.update_latent(rows(N, 1), rows(N, 2))
    c.update_index(_flat_rows(N, 5))
    c.advance(N)
    return c


def _minimax():
    from mlx_vlm.models.minimax_m3_vl.language import MiniMaxM3KVCache

    c = MiniMaxM3KVCache()
    c.update_and_fetch(rows(N, 1), rows(N, 2))
    c.update_index_and_fetch(rows(N, 5, dim=8))
    return c


def _deepseek_v41():
    from mlx_vlm.models.deepseek_v41.language import DeepseekV41Cache

    c = DeepseekV41Cache(2)
    for i in range(2):
        c.window[i] = _flat_rows(4, 1 + i)
        c.kv_state[i] = _flat_rows(2, 3 + i)
        c.score_state[i] = _flat_rows(2, 5 + i)
        c.append_compressed(i, _flat_rows(N // 4, 7 + i))
        c.append_index_keys(i, _flat_rows(N // 4, 9 + i))
    c.advance(N)
    return c


def _int8(cls_name: str):
    from yunshu_engine.kernels import int8_kv

    c = getattr(int8_kv, cls_name).from_kv(_kv())
    c.prefix_cache_reserve(N + ROOM)
    return c


# kind -> factory of one cell at N tokens. The classes and the shapes they are served in: a buffer cut to its rows and one
# with spare capacity (a row writes in place only into the second), a ring before and after it wrapped, the QSA cache whole,
# over a shared prefix and with a decode tail, composites, and the int8 KV option
# (the qN options' QuantRowCache is never stored: its only hand-over, the join, is covered by name in the contract test).
CELLS: dict[str, Any] = {
    "kv": _kv,
    "kv-spare": lambda: _kv(spare=ROOM),
    "arrays": _arrays,
    "ring": lambda: _ring(wrapped=False),
    "ring-wrapped": lambda: _ring(wrapped=True),
    "qsa": _qsa,
    "qsa-spare": lambda: _qsa(spare=ROOM),
    "qsa-tail": lambda: _qsa(tail=3),
    "qsa-shared": lambda: _qsa(shared=True, tail=2),
    "hyv4-spare": lambda: _hyv4(ROOM),
    "chunked": _chunked,
    "pooling": _pooling,
    "list-ring-kv": lambda: CacheList(_ring(wrapped=True), _kv(spare=ROOM)),
    "list-ring-pool": lambda: CacheList(_ring(wrapped=True), _pooling()),
    "list-arrays-kv": lambda: CacheList(_arrays(), _kv(spare=ROOM)),
    "tuple-arrays-kv": lambda: (_arrays(), _kv(spare=ROOM)),
    "latent": _latent,
    "minimax-m3": _minimax,
    "deepseek-v41": _deepseek_v41,
    "int8": lambda: _int8("Int8KVCache"),
    "int8-dequant": lambda: _int8("DequantKVCache"),
}

# whole prompt caches of more than one cell: the hybrid (recurrent + attention) rows several hand-overs only take together
HYBRIDS: dict[str, Any] = {
    "hybrid": lambda: [_arrays(), _kv()],
    "hybrid-spare": lambda: [_arrays(), _kv(spare=ROOM)],
    "hybrid-qsa": lambda: [_arrays(), _qsa(spare=ROOM)],
}
KINDS = (*CELLS, *HYBRIDS)


def make(kind: str) -> list:
    """The prompt cache of ``kind`` at ``N`` tokens, evaluated."""
    cache = HYBRIDS[kind]() if kind in HYBRIDS else [CELLS[kind]()]
    contents(cache)
    return cache


# ---- what a decode step does ---------------------------------------------------------------------------------------


def _children(c: Any):
    if isinstance(c, tuple):
        return list(c)
    return list(c.caches) if isinstance(c, CacheList) else None


def decode_step(c: Any, seed: int, t: int = 1) -> None:
    """One decode step of ``t`` tokens through the cache's own API (lazy: nothing is evaluated)."""
    subs = _children(c)
    if subs is not None:
        for s in subs:
            decode_step(s, seed, t)
        return
    if isinstance(c, ArraysCache):
        # the GDN step's assignments (arch/qwen4/kernels/qwen4_gdn.py) into the state list
        for i, a in enumerate(c.cache):
            c[i] = a * 0 + (seed + i)
        c.advance(t)
        return
    if isinstance(c, PoolingCache):
        for i in range(t):
            kv, gate, _ = c.accumulate_windows(
                _flat_rows(1, seed + i), _flat_rows(1, seed + i + 1), N
            )
            if kv.shape[1]:
                c.update_and_fetch(kv[:, :1])
        return
    if hasattr(c, "append_compressed"):
        for i in range(c.n_layers):
            c.window[i] = _flat_rows(4, seed + i)
            c.kv_state[i] = _flat_rows(2, seed + i)
            c.score_state[i] = _flat_rows(2, seed + i)
            c.append_compressed(i, _flat_rows(t, seed + i))
            c.append_index_keys(i, _flat_rows(t, seed + i))
        c.advance(t)
        return
    if hasattr(c, "update_latent"):
        c.update_latent(rows(t, seed), rows(t, seed + 1))
        c.update_index(_flat_rows(t, seed + 2))
        c.advance(t)
        return
    segments = getattr(c, "update_segments", None)
    k, v = rows(t, seed), rows(t, seed + 1)
    if segments is None or segments(k, v) is None:
        c.update_and_fetch(k, v)
    if hasattr(c, "update_index_and_fetch"):
        c.update_index_and_fetch(rows(t, seed + 2, dim=8))
    if hasattr(c, "update_indexer"):
        c.update_indexer(
            _flat_rows(t, seed + 2), mx.arange(c.offset - t, c.offset)[None]
        )
        c.index_block_keys = mx.concatenate(
            [c.index_block_keys, rows(1, seed + 3, dim=8, heads=1)], 2
        )


def _rolls_back(c: Any) -> bool:
    subs = _children(c)
    if subs is not None:
        return all(_rolls_back(s) for s in subs)
    return hasattr(c, "trim") and not isinstance(
        c, (ArraysCache, PoolingCache, RotatingKVCache)
    )


def trim(c: Any, n: int) -> None:
    subs = _children(c)
    if subs is None:
        c.trim(n)
        return
    for s in subs:
        trim(s, n)


def decode(cache: list, seed: int) -> None:
    """A few decode steps, then (where the class can cut) a verify window with a rejected tail."""
    for i in range(5):
        for c in cache:
            decode_step(c, seed + 10 * i)
    for c in cache:
        if _rolls_back(c):
            decode_step(c, seed + 60, t=3)
            trim(c, 2)
            decode_step(c, seed + 70)


# ---- what a holder reads -------------------------------------------------------------------------------------------


def _raw(a: Any):
    if a.dtype == mx.bfloat16:
        a = a.view(mx.uint16)
    return np.array(a)


def _leaf(a: Any):
    return (str(a.dtype), tuple(a.shape), _raw(a).tobytes())


def _tree(v: Any):
    if isinstance(v, mx.array):
        return _leaf(v)
    if isinstance(v, (list, tuple)):
        return tuple(_tree(x) for x in v)
    return v


def content(c: Any):
    """Everything a holder of ``c`` reads: state bytes, metadata, offsets, padding. Never changes ``c`` (reading ``keys`` of a
    QSA cache in two segments would merge them)."""
    subs = _children(c)
    if subs is not None:
        return tuple(content(s) for s in subs)
    split = getattr(c, "split_view", None)
    got = split() if split is not None else None
    if got is not None:
        kp, vp, tk, tv, t = got
        k = mx.concatenate([kp, tk], 2) if t else kp
        v = mx.concatenate([vp, tv], 2) if t else vp
        state: Any = (
            k,
            v,
            c.index_keys,
            c.index_position_ids,
            c.index_block_keys,
            c.index_block_ratio,
        )
    else:
        state = c.state
    out = [_tree(state), _tree(getattr(c, "meta_state", None))]
    out.append(int(getattr(c, "offset", 0) or 0))
    if isinstance(c, ArraysCache):
        out += [_tree(c.left_padding), _tree(c.lengths)]
    return tuple(out)


def contents(cache: Any):
    return None if cache is None else [content(c) for c in cache]


def _copy_value(v: Any, memo: dict):
    if isinstance(v, mx.array):
        got = mx.array(_raw(v))
        return got.view(mx.bfloat16) if v.dtype == mx.bfloat16 else got
    if type(v) in (list, tuple):
        return type(v)(_copy_value(x, memo) for x in v)
    if isinstance(v, dict):
        return {k: _copy_value(x, memo) for k, x in v.items()}
    if hasattr(v, "__dict__") and not isinstance(v, type):
        return isolated_cell(v)
    return v


def isolated_cell(c: Any):
    """A copy of ``c`` through host memory, sharing no array, list or object with it: what ``c`` must behave like."""
    if isinstance(c, tuple):
        return tuple(isolated_cell(s) for s in c)
    out = type(c).__new__(type(c))
    for k, v in c.__dict__.items():
        out.__dict__[k] = _copy_value(v, {})
    return out


def isolated(cache: list) -> list:
    return [isolated_cell(c) for c in cache]
