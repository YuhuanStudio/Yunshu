"""``sliding_window_attention`` (MODM M-8): attention whose layer reads only its last ``window`` keys.

Sibling of ``blocks.kv.slot_attention`` (plain GQA over ragged slot KV). Per row and window position ``j`` the keys read
are ``[max(0, n0 + j + 1 - window), n0 + j + 1)``: the stock causal sliding-window mask (a query sees itself and at
most ``window - 1`` keys before it), as one stock ``sdpa_vector`` call over that slice, so a position's bits do not
depend on the other rows. Slot KV stays full length (ring eviction is a later step). A shared-KV layer (Gemma-4's
last layers) owns no keys: ``kv_source`` names the earlier layer whose slot buffers it reads. q/k/v norms are the module's own
(Gemma-3: q/k RMSNorm; Gemma-4: q/k RMSNorm plus a scale-free v norm); absent norms are skipped. The block is chosen by
structure (the plan probe), never by family name.
"""

from __future__ import annotations

from typing import Any, ClassVar

import mlx.core as mx

from .kv import _scatter_rows
from .protocol import Invariance, KVSpec
from .registry import register

# the spellings families use for the window: mlx-lm / HF ``sliding_window``, ``window_size``; ``sliding_window_size`` (Inkling's config); the module's own
# ``sliding`` (the window of a sliding layer, 0 on a global one)
_WINDOW_NAMES = ("window_size", "sliding_window", "sliding_window_size", "sliding")


def _window_of(module: Any, cfg: Any) -> int | None:
    for src in (module, getattr(module, "config", None), cfg):
        if src is None:
            continue
        for name in _WINDOW_NAMES:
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
        from .attn_plain import head_counts

        self.n_heads, self.n_kv_heads = head_counts(module)
        self.kv_source: int | None = (
            None  # a shared-KV layer: the layer index whose slot buffers it reads (``kv_sources``)
        )

    @classmethod
    def bind(cls, module: Any, cfg: Any, index: int = 0) -> SlidingWindowAttention:
        window = _window_of(module, cfg)
        if window is None:
            raise ValueError("sliding_window_attention: no sliding window size found")
        return cls(module, window, index)

    def native(
        self,
        x: mx.array,
        mask: Any = None,
        cache: Any = None,
        shared_kv: Any = None,
        offset: Any = None,
    ) -> Any:
        """The model's own per-row call (Gemma-4 convention: ``module(x, mask, cache, shared_kv=, offset=)`` returning
        ``(output, (keys, values), offset)``), same arithmetic as the module's forward over its own projections, norms,
        rope and native cache. A module that does not follow that convention (no ``use_k_eq_v``) runs its own forward."""
        m = self.m
        if not hasattr(m, "use_k_eq_v"):
            if shared_kv is not None or offset is not None:
                return m(x, mask, cache, shared_kv=shared_kv, offset=offset)
            return m(x, mask, cache)
        # the sdpa of the library the module comes from (mlx-lm and mlx-vlm spell the cache-aware mask handling differently: a rotating cache
        # with the other library's version reads the wrong mask shape)
        import sys

        scaled_dot_product_attention: Any = getattr(
            sys.modules.get(type(m).__module__), "scaled_dot_product_attention", None
        )
        if scaled_dot_product_attention is None:
            from mlx_vlm.models.base import (
                scaled_dot_product_attention as fallback_sdpa,
            )

            scaled_dot_product_attention = fallback_sdpa

        B, L, _ = x.shape
        d = int(m.head_dim)
        queries = m.q_norm(m.q_proj(x).reshape(B, L, self.n_heads, d))
        if shared_kv is not None:
            keys, values = shared_kv
        else:
            keys = m.k_proj(x).reshape(B, L, self.n_kv_heads, d)
            values = (
                keys if m.use_k_eq_v else m.v_proj(x).reshape(B, L, self.n_kv_heads, d)
            )
            offset = mx.array(cache.offset) if cache is not None else 0
            keys = m.k_norm(keys).transpose(0, 2, 1, 3)
            keys = m.rope(keys, offset=offset)
            values = m.v_norm(values).transpose(0, 2, 1, 3)
            if cache is not None:
                keys, values = cache.update_and_fetch(keys, values)
        queries = m.rope(queries.transpose(0, 2, 1, 3), offset=offset)
        out = scaled_dot_product_attention(
            queries, keys, values, cache=cache, scale=m.scale, mask=mask
        )
        out = out.transpose(0, 2, 1, 3).reshape(B, L, -1)
        return m.o_proj(out), (keys, values), offset

    def _staged(self) -> Any:
        """The staged block over a module that does not follow the Gemma-4 call convention (gemma3: q/k norms, rope at the cache offset, sdpa with the
        window mask); None when the staged block cannot read it."""
        if "_staged_block" not in self.__dict__:
            from .attn_stages import StagedGQA

            try:
                self.__dict__["_staged_block"] = StagedGQA(self.m, self.index)
            except (AttributeError, ValueError) as exc:
                self.__dict__["_staged_block"] = None
                self.__dict__["staged_refusal"] = f"{type(exc).__name__}: {exc}"[:120]
        return self.__dict__["_staged_block"]

    @property
    def stackable(self) -> bool:
        """Rows stack through the Gemma-4 arithmetic below, or through the staged block for any other module it can read."""
        return hasattr(self.m, "use_k_eq_v") or self._staged() is not None

    def native_rows(
        self,
        x: mx.array,
        masks: list,
        caches: list,
        shared_kvs: list,
        offsets: list,
        position_ids: list | None = None,
        position_embeddings: list | None = None,
    ) -> Any:
        """``native`` for R decode rows stacked on the batch axis (``x`` [R, 1, D]): projections, norms, rope (one offset per row) and the
        output projection once over the rows, the row's own cache update and sdpa call once per row. Returns ``(output, Rows of
        (keys, values), Rows of offsets)``."""
        if not hasattr(self.m, "use_k_eq_v"):
            return self._staged().native_rows(
                x,
                masks,
                caches,
                shared_kvs,
                offsets,
                position_ids=position_ids,
                position_embeddings=position_embeddings,
            )
        import sys

        from .attn_stages import _stack_offsets
        from .rows import Rows

        m = self.m
        sdpa: Any = getattr(
            sys.modules.get(type(m).__module__), "scaled_dot_product_attention", None
        )
        if sdpa is None:
            from mlx_vlm.models.base import (
                scaled_dot_product_attention as fallback_sdpa,
            )

            sdpa = fallback_sdpa

        r, n, _ = x.shape
        d = int(m.head_dim)
        queries = m.q_norm(m.q_proj(x).reshape(r, n, self.n_heads, d))
        keys: list = []
        values: list = []
        if shared_kvs[0] is not None:
            keys = [kv[0] for kv in shared_kvs]
            values = [kv[1] for kv in shared_kvs]
            offs = list(offsets)
        else:
            k = m.k_proj(x).reshape(r, n, self.n_kv_heads, d)
            v = k if m.use_k_eq_v else m.v_proj(x).reshape(r, n, self.n_kv_heads, d)
            offs = [mx.array(c.offset) if c is not None else 0 for c in caches]
            k = m.rope(m.k_norm(k).transpose(0, 2, 1, 3), offset=_stack_offsets(offs))
            v = m.v_norm(v).transpose(0, 2, 1, 3)
            for i in range(r):
                if caches[i] is not None:
                    ki, vi = caches[i].update_and_fetch(k[i : i + 1], v[i : i + 1])
                else:
                    ki, vi = k[i : i + 1], v[i : i + 1]
                keys.append(ki)
                values.append(vi)
        queries = m.rope(queries.transpose(0, 2, 1, 3), offset=_stack_offsets(offs))
        outs = [
            sdpa(
                queries[i : i + 1],
                keys[i],
                values[i],
                cache=caches[i],
                scale=m.scale,
                mask=masks[i],
            )
            for i in range(r)
        ]
        out = mx.concatenate(outs, axis=0).transpose(0, 2, 1, 3).reshape(r, n, -1)
        return (
            m.o_proj(out),
            Rows(list(zip(keys, values, strict=True))),
            Rows(list(offs)),
        )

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
        shared = bool(getattr(m, "is_kv_shared_layer", False))
        if shared and self.kv_source is None:
            raise NotImplementedError(
                "sliding_window_attention: a shared-KV layer needs the source layer it reads (bind it with kv_sources)"
            )
        if cache.int8:
            raise NotImplementedError("sliding_window_attention: int8 slot KV")
        B, T = len(spans.slots), spans.T
        H, HKV = self.n_heads, self.n_kv_heads
        q = lane(m.q_proj, x)
        D = int(q.shape[-1]) // H
        q = q.reshape(B, T, H, D)
        if hasattr(m, "q_norm"):
            q = m.q_norm(q)
        q = q.transpose(0, 2, 1, 3)
        offsets = spans.offsets
        q = m.rope(q, offset=offsets)
        if shared:
            # the source layer wrote this step's keys before this layer ran (it precedes every layer that shares it):
            # read its slot buffers, own no keys
            src = self.kv_source
            assert src is not None
            k_buf, v_buf = cache.k[src], cache.v[src]
        else:
            k = lane(m.k_proj, x)
            v_proj = getattr(m, "v_proj", None)
            v = (
                lane(v_proj, x) if v_proj is not None else k
            )  # K == V layers share the raw projection
            k = k.reshape(B, T, HKV, D)
            v = v.reshape(B, T, HKV, D)
            if hasattr(m, "k_norm"):
                k = m.k_norm(k)
            if hasattr(m, "v_norm"):
                v = m.v_norm(v)
            k = k.transpose(0, 2, 1, 3)
            v = v.transpose(0, 2, 1, 3)
            k = m.rope(k, offset=offsets)
            i = self.index
            cache._buf(i, k)
            k_buf, v_buf = cache.k[i], cache.v[i]
            assert k_buf is not None and v_buf is not None
            idx = spans.scatter_index(HKV, cache.cap)
            cache.k[i] = k_buf = _scatter_rows(k_buf, idx, k)
            cache.v[i] = v_buf = _scatter_rows(v_buf, idx, v)
        assert k_buf is not None and v_buf is not None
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


def kv_sources(layer_types: list[str], shared_layers: int) -> dict[int, int]:
    """Layer -> the layer whose keys it reads, for a model whose last ``shared_layers`` layers share the KV of the last
    earlier layer of their own type (Gemma-4: ``previous_kvs``); layers that own their keys are absent."""
    n = len(layer_types)
    first = n - shared_layers
    if shared_layers <= 0 or first <= 0:
        return {}
    last_of: dict[str, int] = {}
    for i in range(first):
        last_of[layer_types[i]] = i
    return {j: last_of[layer_types[j]] for j in range(first, n)}


register("attention", SlidingWindowAttention)
