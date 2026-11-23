"""Sparse-attention indexer block (MODM M-6, DSA ``index_topk``): kv kind ``mla_latent_indexed``.

The indexer scores every stored key against each window token (``sum_h relu(q_h . k) * w_h``) and keeps the top
``index_topk`` positions; the MLA attention then reads only those latent rows. This block is the executable twin of
the upstream ``Indexer`` (mlx-vlm ``deepseek_v32`` / ``glm_moe_dsa``) on the decode rows' ragged slots:

* the single indexer key per token (``wk`` -> ``k_norm`` -> rope) is written to the row's slot of ``cache`` layer
  ``index`` (one KV head of width ``index_head_dim``);
* every window position scores over exactly the keys it may see (``n0 + j + 1``), one call per row and position, so a
  row's bits never depend on the other rows (the projections go through the row-exact ``lane``);
* selection is the upstream ``mx.argpartition(scores, kth=-k)[-k:]`` on the same-shaped scores, so the chosen set and
  the order are the module's own (ties are argpartition's, not re-ranked). A position with ``<= k`` visible keys
  returns all of them in order, padded with ``-1``.

Call: ``block(x, spans, lane, cache, qr=...)``; ``x`` is the pre-normed hidden ``[B*T, D]``, ``qr`` the attention's
q-lora residual ``[B*T, q_lora_rank]`` (what the module's own ``Indexer`` takes as its second argument; the MLA block
computes it anyway). Returns int32 ``[B*T, k]``.
"""

from __future__ import annotations

from typing import Any, ClassVar

import mlx.core as mx

from .kv import _scatter_rows
from .protocol import Invariance, KVSpec
from .registry import register


class LatentIndexer:
    kind: ClassVar[str] = "mla_latent_indexed"
    invariance: ClassVar[Invariance] = Invariance(False)

    def __init__(self, module: Any, index: int = 0):
        self.m = module
        self.index = int(index)
        self.topk = int(module.index_topk)
        self.n_heads = int(module.n_heads)
        self.head_dim = int(module.head_dim)

    @classmethod
    def bind(cls, module, cfg=None, index: int = 0) -> LatentIndexer:
        return cls(module, index)

    def kv_spec(self) -> KVSpec:
        return KVSpec("mla_latent_indexed", 1, self.head_dim)

    def __call__(self, x, spans, lane, cache, qr=None):
        if qr is None:
            raise ValueError("LatentIndexer needs the q-lora residual qr")
        m, B, T = self.m, len(spans.slots), spans.T
        nh, hd, k_top = self.n_heads, self.head_dim, self.topk
        q = lane(m.wq_b, qr).reshape(B, T, nh, hd).transpose(0, 2, 1, 3)
        k = m.k_norm(lane(m.wk, x)).reshape(B, T, 1, hd).transpose(0, 2, 1, 3)
        w = lane(m.weights_proj, x) * (nh**-0.5 * m.softmax_scale)
        w = w.reshape(B, T, nh)
        n0 = [int(n) for n in spans.n0]
        # rope per row at its own integer offset: the module's call, whatever else shares the step
        q = (
            mx.concatenate([m.rope(q[b : b + 1], offset=n0[b]) for b in range(B)])
            if B > 1
            else m.rope(q, offset=n0[0])
        )
        k = (
            mx.concatenate([m.rope(k[b : b + 1], offset=n0[b]) for b in range(B)])
            if B > 1
            else m.rope(k, offset=n0[0])
        )
        cache._buf(self.index, k)
        k_buf = cache.k[self.index]
        if B == 1:
            s, n = int(spans.slots[0]), n0[0]
            k_buf[s : s + 1, :, n : n + T, :] = k
        else:
            cache.k[self.index] = k_buf = _scatter_rows(
                k_buf, spans.scatter_index(1, cache.cap), k
            )
        rows = []
        for b in range(B):
            s0 = int(spans.slots[b])
            for j in range(T):
                n_j = n0[b] + j + 1
                if n_j <= k_top:
                    pad = mx.full((k_top - n_j,), -1, dtype=mx.int32)
                    rows.append(mx.concatenate([mx.arange(n_j, dtype=mx.int32), pad]))
                    continue
                keys = k_buf[s0 : s0 + 1, :, :n_j, :]
                scores = mx.maximum(
                    q[b : b + 1, :, j : j + 1] @ keys.swapaxes(-1, -2), 0
                )
                scores = scores * w[b, j].reshape(1, nh, 1, 1)
                scores = scores.sum(axis=1, keepdims=True)
                top = mx.argpartition(scores, kth=-k_top, axis=-1)[..., -k_top:]
                rows.append(top.reshape(k_top).astype(mx.int32))
        return mx.stack(rows)


register("kv", LatentIndexer)
