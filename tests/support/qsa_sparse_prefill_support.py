"""Shared helpers of test_qsa_sparse_prefill.py (moved to tests/support so other test modules do not import a test module)."""

from __future__ import annotations

import mlx.core as mx
import numpy as np

H, KV, D, TOPK, BLOCK = 24, 2, 256, 512, 4


def make(rows=192, keys=2700, seed=0):
    rng = np.random.default_rng(seed)
    cap = keys + 100  # keys live in a larger buffer, as in the cache
    q = mx.array(rng.normal(size=(1, H, rows, D)).astype(np.float32)).astype(
        mx.bfloat16
    )
    k = mx.array(rng.normal(size=(1, KV, cap, D)).astype(np.float32)).astype(
        mx.bfloat16
    )
    v = mx.array(rng.normal(size=(1, KV, cap, D)).astype(np.float32)).astype(
        mx.bfloat16
    )
    k_view, v_view = k[:, :, :keys, :], v[:, :, :keys, :]
    ends = np.arange(keys - rows + 1, keys + 1, dtype=np.int32)
    blocks = np.full((1, rows, TOPK), -1, dtype=np.int32)
    for i, end in enumerate(ends):
        complete = int(end) // BLOCK
        pick = rng.permutation(complete)[:TOPK]
        blocks[0, i, : len(pick)] = pick
    return q, k_view, v_view, mx.array(blocks), mx.array(ends[None])


def reference(q, k, v, blocks, ends, scale):
    """fp32 attention over each row's selected blocks and tail tokens."""
    rows = q.shape[2]
    blocks_np, ends_np = np.array(blocks)[0], np.array(ends)[0]
    out = np.zeros((1, H, rows, D), dtype=np.float32)
    kf, vf = np.array(k.astype(mx.float32))[0], np.array(v.astype(mx.float32))[0]
    qf = np.array(q.astype(mx.float32))[0]
    for r in range(rows):
        sel = blocks_np[r][blocks_np[r] >= 0]
        ids = np.concatenate(
            [
                (sel[:, None] * BLOCK + np.arange(BLOCK)).ravel(),
                np.arange((ends_np[r] // BLOCK) * BLOCK, ends_np[r]),
            ]
        )
        for h in range(H):
            s = (qf[h, r] @ kf[h // (H // KV)][ids].T) * scale
            p = np.exp(s - s.max())
            out[0, h, r] = (p / p.sum()) @ vf[h // (H // KV)][ids]
    return out
