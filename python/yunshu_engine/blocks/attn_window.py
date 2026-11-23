"""``sliding_window_attention`` (MODM M-8): attention whose layer reads only its last ``window`` keys.

Sibling of ``blocks.kv.slot_attention`` (plain GQA over ragged slot KV). Per row and window position ``j`` the keys read
are ``[max(0, n0 + j + 1 - window), n0 + j + 1)``: the stock causal sliding-window mask (a query sees itself and at
most ``window - 1`` keys before it), as one stock ``sdpa_vector`` call over that slice, so a position's bits do not
depend on the other rows. Slot KV stays full length (ring eviction is a later step). q/k/v norms are the module's own
(Gemma-3: q/k RMSNorm; Gemma-4: q/k RMSNorm plus a scale-free v norm); absent norms are skipped. The block is chosen by
structure (the plan probe), never by family name.
"""

from __future__ import annotations

from typing import Any, ClassVar

import mlx.core as mx

from .kv import _scatter_rows
from .protocol import Invariance, KVSpec
from .registry import register


def _window_of(module: Any, cfg: Any) -> int | None:
    for src in (module, getattr(module, "config", None), cfg):
        if src is None:
            continue
        for name in ("window_size", "sliding_window"):
            value = src.get(name) if isinstance(src, dict) else getattr(src, name, None)
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                return value
    return None


class SlidingWindowAttention:
    kind: ClassVar[str] = "sliding_window_attention"
    invariance: ClassVar[Invariance] = Invariance(False)

    def __init__(self, module: Any, window: int, index: int = 0):
        self.m = module
        self.window = window
        self.index = index
        self.n_heads = int(module.n_heads)
        self.n_kv_heads = int(module.n_kv_heads)

    @classmethod
    def bind(cls, module: Any, cfg: Any, index: int = 0) -> SlidingWindowAttention:
        window = _window_of(module, cfg)
        if window is None:
            raise ValueError("sliding_window_attention: no sliding window size found")
        if getattr(module, "is_kv_shared_layer", False):
            raise ValueError(
                "sliding_window_attention: shared-KV layers are not served"
            )
        return cls(module, window, index)

    def kv_spec(self) -> KVSpec:
        d = getattr(self.m, "head_dim", None)
        return KVSpec(
            "rotating_window",
            self.n_kv_heads,
            None if d is None else int(d),
            window=self.window,
        )

    def __call__(self, x: mx.array, spans: Any, lane: Any, cache: Any) -> mx.array:
        m = self.m
        if cache.int8:
            raise NotImplementedError("sliding_window_attention: int8 slot KV")
        B, T = len(spans.slots), spans.T
        H, HKV = self.n_heads, self.n_kv_heads
        q = lane(m.q_proj, x)
        k = lane(m.k_proj, x)
        v_proj = getattr(m, "v_proj", None)
        v = (
            lane(v_proj, x) if v_proj is not None else k
        )  # K == V layers share the raw projection
        D = int(q.shape[-1]) // H
        q = q.reshape(B, T, H, D)
        k = k.reshape(B, T, HKV, D)
        v = v.reshape(B, T, HKV, D)
        if hasattr(m, "q_norm"):
            q = m.q_norm(q)
        if hasattr(m, "k_norm"):
            k = m.k_norm(k)
        if hasattr(m, "v_norm"):
            v = m.v_norm(v)
        q = q.transpose(0, 2, 1, 3)
        k = k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)
        offsets = spans.offsets
        q = m.rope(q, offset=offsets)
        k = m.rope(k, offset=offsets)
        i = self.index
        cache._buf(i, k)
        k_buf, v_buf = cache.k[i], cache.v[i]
        assert k_buf is not None and v_buf is not None
        idx = spans.scatter_index(HKV, cache.cap)
        cache.k[i] = k_buf = _scatter_rows(k_buf, idx, k)
        cache.v[i] = v_buf = _scatter_rows(v_buf, idx, v)
        rows = []
        for b in range(B):
            s0, n0 = int(spans.slots[b]), int(spans.n0[b])
            parts = []
            for j in range(T):
                end = n0 + j + 1
                start = max(0, end - self.window)
                parts.append(
                    mx.fast.scaled_dot_product_attention(
                        q[b : b + 1, :, j : j + 1],
                        k_buf[s0 : s0 + 1, :, start:end, :],
                        v_buf[s0 : s0 + 1, :, start:end, :],
                        scale=m.scale,
                        mask=None,
                    )
                )
            rows.append(parts[0] if T == 1 else mx.concatenate(parts, axis=2))
        out = rows[0] if B == 1 else mx.concatenate(rows)
        out = out.transpose(0, 2, 1, 3).reshape(B * T, H * D)
        result: mx.array = lane(m.o_proj, out)
        return result


register("attention", SlidingWindowAttention)
