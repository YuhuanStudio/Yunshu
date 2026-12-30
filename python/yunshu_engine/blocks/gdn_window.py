"""Gated DeltaNet window recurrence as an attention block (MODM, MODV2 PU-3): kind ``gated_delta``.

One class owns the GDN recurrence kernels and their install (``GDNWindowRecurrence.install``: the ``gated_delta_kernel``
patch of ``kernels/gdn_prefill`` and, for the Flash-Next geometry, the cache-replay / fused-verify wiring). The geometry the fused plans admit lives in
``GDNWindowRecurrence.GEOMETRIES`` and nowhere else; the arithmetic is the module's own forward (stacked projections on
the row-exact ``lane``, causal conv + SiLU over ``[conv state | window]``, q/k normalisation, the delta-rule recurrence
through ``gated_delta_update`` so an installed kernel applies, gated norm, out projection), run per row on that row's
slot state, so a row's bits do not depend on the other rows.

The recurrent state has no key buffers: it lives on the ragged ``Slots`` as ``cache.gdn_state[index] = [conv, state]``,
``conv`` ``[S, K-1, conv_dim]`` and ``state`` ``[S, Hv, Dv, Dk]`` fp32, indexed by slot like the KV buffers.
"""

from __future__ import annotations

from typing import Any, ClassVar, Self, cast

import mlx.core as mx
import mlx.nn as nn

from .protocol import Invariance, KVSpec
from .registry import register

# The families that run the fused verify plan register how their layer loops are pointed at it (no arch import here).
_REPLAY_PROVIDERS: list = []


def register_cache_replay(point: Any) -> None:
    """``point() -> bool`` points one family's layer loops at the fused verify plan; registered once per callable."""
    if point not in _REPLAY_PROVIDERS:
        _REPLAY_PROVIDERS.append(point)


class GDNWindowRecurrence:
    kind: ClassVar[str] = "gated_delta"
    invariance: ClassVar[Invariance] = Invariance(True, alignment=64)
    # (n_k_heads, n_v_heads, head_dim) the fused window plans admit; the single place the rule lives
    # (key heads, value heads, head dim): the preview and the official Qwen4-35B-A3B
    GEOMETRIES: ClassVar[tuple[tuple[int, int, int], ...]] = (
        (16, 48, 128),
        (16, 32, 128),
    )

    def __init__(self, module: Any, index: int = 0):
        self.module = module
        self.index = int(index)
        self.fused = self.geometry_ok(
            int(module.num_k_heads), int(module.num_v_heads), int(module.head_k_dim)
        ) and int(module.head_v_dim) == int(module.head_k_dim)

    @staticmethod
    def geometry_ok(n_k_heads: int, n_v_heads: int, head_dim: int) -> bool:
        return (
            int(n_k_heads),
            int(n_v_heads),
            int(head_dim),
        ) in GDNWindowRecurrence.GEOMETRIES

    # ── install: the one entry point for the GDN recurrence kernels ──────────────────

    @staticmethod
    def install_cache_replay(verifier: Any) -> bool:
        """Flash-Next geometry: the ArraysCache ``deferred`` recurrent-state record, then both qwen4_exp layer loops'
        ``_gated_delta`` / ``_gated_delta_rows`` pointed at the fused verify plan (``qwen4_gdn.gated_delta*``).
        Idempotent; False when mlx-vlm has no Qwen4 module."""
        from yunshu_engine.kernels.omlx_q4 import gdn_verify_fused

        if not _REPLAY_PROVIDERS or not all(
            point(verifier) for point in _REPLAY_PROVIDERS
        ):
            return False
        cast(Any, gdn_verify_fused).apply_arrays_cache_replay_patch()
        return True

    @staticmethod
    def install(
        chunked: bool = True,
        family: str | None = None,
        *,
        cache_replay: bool = False,
        model: Any = None,
        verifier: Any = None,
    ) -> bool:
        """Patch ``gated_delta_kernel`` with the split-aware dispatch of ``kernels/gdn_prefill`` (idempotent,
        family-scoped state through ``kernels/scope``); with ``cache_replay`` also the Flash-Next cache/verify install.
        True when the kernel patch is active (and, with ``cache_replay``, the verify install took)."""
        from yunshu_engine.kernels import gdn_prefill

        ok = gdn_prefill._patch_kernel(chunked, family, model)
        if cache_replay:
            if verifier is None:
                raise ValueError("cache replay needs the model's private verifier")
            ok = GDNWindowRecurrence.install_cache_replay(verifier) and ok
        return ok

    @classmethod
    def bind(cls, module: Any, cfg: Any = None, index: int = 0) -> Self:
        return cls(module, index)

    def kv_spec(self) -> KVSpec:
        return KVSpec("recurrent_state", None, None, recurrent=True)

    # ── state on the slots ────────────────────────────────────────────────────────

    def _buffers(self, cache: Any, slot_max: int, dtype: Any) -> list:
        m = self.module
        table = cache.__dict__.setdefault("gdn_state", {})
        rows = max(int(getattr(cache, "S", 0)), slot_max + 1)
        buf = table.get(self.index)
        if buf is None:
            buf = [
                mx.zeros((rows, m.conv_kernel_size - 1, m.conv_dim), dtype=dtype),
                mx.zeros(
                    (rows, m.num_v_heads, m.head_v_dim, m.head_k_dim), dtype=mx.float32
                ),
            ]
            table[self.index] = buf
        elif buf[0].shape[0] < rows:
            grow = rows - buf[0].shape[0]
            for i in (0, 1):
                buf[i] = mx.concatenate(
                    [buf[i], mx.zeros((grow, *buf[i].shape[1:]), buf[i].dtype)]
                )
        return cast(list[Any], buf)

    def seed(self, cache: Any, slot: int, conv: mx.array, state: mx.array) -> None:
        """Put one row's ``[1, K-1, conv_dim]`` conv state and ``[1, Hv, Dv, Dk]`` recurrent state in ``slot``."""
        buf = self._buffers(cache, int(slot), conv.dtype)
        buf[0] = _put(buf[0], int(slot), conv.astype(buf[0].dtype))
        buf[1] = _put(buf[1], int(slot), state.astype(buf[1].dtype))

    def state_of(self, cache: Any, slot: int) -> tuple[mx.array, mx.array]:
        buf = cache.gdn_state[self.index]
        s = int(slot)
        return buf[0][s : s + 1], buf[1][s : s + 1]

    # ── the window ────────────────────────────────────────────────────────────────

    def window(self, x: mx.array, spans: Any, lane: Any, cache: Any) -> mx.array:
        """``x`` [B*T, D] pre-normed; returns the layer output [B*T, D]. Each row's state is read from and written
        back to its slot."""
        from mlx_vlm.models.qwen3_5 import gated_delta as gd

        m = self.module
        T = int(spans.T)
        slots = [int(s) for s in spans.slots]
        buf = self._buffers(cache, max(slots), x.dtype)
        mixed = lane(m.in_proj_qkv, x)
        z = lane(m.in_proj_z, x)
        b = lane(m.in_proj_b, x)
        a = lane(m.in_proj_a, x)
        outs = []
        for r, slot in enumerate(slots):
            lo, hi = r * T, (r + 1) * T
            conv_input = mx.concatenate(
                [buf[0][slot : slot + 1].astype(x.dtype), mixed[lo:hi][None]], axis=1
            )
            keep = conv_input[:, -(m.conv_kernel_size - 1) :]
            if T == 1 and m.conv1d.weight.dtype in (mx.bfloat16, mx.float16):
                conv_out = nn.silu(m._causal_conv1d_decode(conv_input))
            else:
                conv_out = nn.silu(m.conv1d(conv_input))
            q, k, v = [
                t.reshape(1, T, h, d)
                for t, h, d in zip(
                    mx.split(conv_out, [m.key_dim, 2 * m.key_dim], -1),
                    [m.num_k_heads, m.num_k_heads, m.num_v_heads],
                    [m.head_k_dim, m.head_k_dim, m.head_v_dim],
                    strict=True,
                )
            ]
            q, k = m._normalize_qk(q, k)
            out, new_state = getattr(
                m, "_yunshu_gated_delta_update", gd.gated_delta_update
            )(
                q,
                k,
                v,
                a[lo:hi][None],
                b[lo:hi][None],
                m.A_log,
                m.dt_bias,
                state=buf[1][slot : slot + 1],
                mask=None,
                use_kernel=not m.training,
            )
            buf[0] = _put(buf[0], slot, keep.astype(buf[0].dtype))
            buf[1] = _put(buf[1], slot, new_state.astype(buf[1].dtype))
            zr = z[lo:hi].reshape(1, T, -1, m.head_v_dim)
            outs.append(m.norm(out, zr).reshape(T, -1))
        return cast(mx.array, lane(m.out_proj, mx.concatenate(outs, axis=0)))

    def __call__(self, x: mx.array, spans: Any, lane: Any, cache: Any) -> mx.array:
        return self.window(x, spans, lane, cache)


def _put(buf: mx.array, slot: int, row: mx.array) -> mx.array:
    buf[slot : slot + 1] = row
    return buf


register("attention", GDNWindowRecurrence)
