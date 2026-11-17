"""One partial-accept GDN replay: the state after the accepted window rows, from the window's start state.

The tree verify (``tree_verify``), the DFlash fast tree (``dflash_fast``) and the batch commits all replay the rows of
the accepted path onto the start state with the verify kernel's per-step arithmetic. This module holds that kernel
once (it was written four times). One source, built in the variants the callers need:

* gates computed in the kernel from the raw ``a`` / ``b`` projections (the tree verify), or read from precomputed
  ``G`` / ``BETA`` arrays (the DFlash fast tree, whose forward already made them); the same floats either way, a
  window wider than one simdgroup reads its later rows' gates from the arrays (``wide``);
* with the commit's conv tail copied by the same threads (``tail``): one dispatch per GDN layer instead of two.

``GdnRows`` is the record a GDN window layer keeps for its commit: ``(k, v, a, b)`` plus optional precomputed gates.
"""

from __future__ import annotations

import hashlib
import logging
from typing import Any

import mlx.core as mx

from yunshu_engine.arch.qwen35.kernels.omlx import qwen35_gdn_verify_fused as gv

_REPLAY = (
    gv._PROLOGUE
    + """
    {
        int keep = count[0];
        float lane_g = 0.0f, lane_b = 0.0f;
        if (int(lane) < keep) {
            int gi = (b_idx * P + path[lane]) * Hv + hv;
            lane_g = gdn_decay(pa[gi], dtb, neg_a);
            lane_b = gdn_beta(pb[gi]);
        }
        for (int t = 0; t < keep; ++t) {
            int row = path[t];
            float gt = simd_shuffle(lane_g, ushort(t));
            float bt = simd_shuffle(lane_b, ushort(t));
            auto kp = pk + ((b_idx * P + row) * Hk + hk) * Dk + lane * NK;
            float kv = 0.0f;
            for (int i = 0; i < NK; ++i) {
                st[i] = st[i] * gt;
                kv += st[i] * kp[i];
            }
            kv = simd_sum(kv);
            float delta = (pv[((b_idx * P + row) * Hv + hv) * Dv + dv] - kv) * bt;
            for (int i = 0; i < NK; ++i)
                st[i] = st[i] + kp[i] * delta;
        }
        auto o = state_out + (n * Dv + dv) * Dk + lane * NK;
        for (int i = 0; i < NK; ++i)
            o[i] = st[i];
    }
"""
)


# The commit's conv tail (the last three conv inputs of the committed path) copied by the same
# threads that finish the state replay: one dispatch and one Python call per GDN layer instead of
# two. A pure copy, so bits equal the gather it replaces. Needs 3 * C <= threads in the grid.
_TAIL_COPY = """
    {
        uint tid = (n * Dv + dv) * 32 + lane;
        if (tid < 3 * C) {
            uint j = tid / C;
            uint c = tid - j * C;
            int src = tail_src[j];
            tail_out[tid] = src < 3 ? conv_prev[src * C + c] : mixed[(src - 3) * C + c];
        }
    }
"""
TAIL_INPUTS = ["conv_prev", "mixed", "tail_src"]


def tail_fits(layer, conv_prev, mixed) -> bool:
    """The fused tail copy covers the conv state with the replay kernel's own threads."""
    c = int(conv_prev.shape[-1])
    return (
        conv_prev.ndim == 3
        and mixed.dtype == conv_prev.dtype
        and int(mixed.shape[-1]) == int(conv_prev.shape[-1])
        and int(conv_prev.shape[0]) == 1
        and int(conv_prev.shape[1]) == 3
        and 3 * c <= 32 * int(layer.head_v_dim) * int(layer.num_v_heads)
    )


def tail_template(conv_prev):
    return [("C", int(conv_prev.shape[-1]))]


# Gates of row t: lanes 0..31 hold rows 0..31 (one shuffle); a wider window's later rows
# load theirs. Every lane runs the shuffle (uniform control flow).
WIDE_G = "float gt = simd_shuffle(lane_g, ushort(t & 31)); if (t >= 32) gt = G[{0}];"
WIDE_B = "float bt = simd_shuffle(lane_b, ushort(t & 31)); if (t >= 32) bt = BETA[{0}];"
ROW_GATE = "(b_idx * P + row) * Hv + hv"

logger = logging.getLogger(__name__)
_KERNELS: dict[tuple[bool, bool], Any] = {}


def name_of(base: str, source: str) -> str:
    return base + "_" + hashlib.sha256((gv._HELPERS + source).encode()).hexdigest()[:16]


def _source(pre: bool, tail: bool) -> str:
    source = _REPLAY + (_TAIL_COPY if tail else "")
    if not pre:
        return source
    source = source.replace("gdn_decay(pa[gi], dtb, neg_a)", "G[gi]").replace("gdn_beta(pb[gi])", "BETA[gi]")
    for old, new in (
        ("float gt = simd_shuffle(lane_g, ushort(t));", WIDE_G.format(ROW_GATE)),
        ("float bt = simd_shuffle(lane_b, ushort(t));", WIDE_B.format(ROW_GATE)),
    ):
        if source.count(old) != 1:
            raise RuntimeError("replay source changed: " + old)
        source = source.replace(old, new)
    return source


def _kernel(pre: bool, tail: bool) -> Any:
    kernel = _KERNELS.get((pre, tail))
    if kernel is None:
        source = _source(pre, tail)
        gates = ["G", "BETA"] if pre else ["pa", "pb"]
        base = "yunshu_tree_gate_replay" if pre else "yunshu_gdn_replay_path"
        base += "_tail" if tail else ""
        logger.info("GDN replay kernel built (%s gates, %s)", "precomputed" if pre else "in-kernel", "with conv tail" if tail else "state only")
        kernel = _KERNELS[(pre, tail)] = mx.fast.metal_kernel(
            name=name_of(base, source) if pre else base,
            input_names=["state_in", "A_log", "dt_bias", "pk", "pv", *gates, "path", "count"]
            + (TAIL_INPUTS if tail else []),
            output_names=["state_out", "tail_out"] if tail else ["state_out"],
            source=source,
            header=gv._HELPERS,
        )
    return kernel


class GdnRows(tuple):
    """``(k, v, a, b)`` of a GDN window layer, with the precomputed gates ``(g, beta)`` when its forward made them."""

    def __new__(cls, k, v, a, b, g=None, beta=None):
        result = super().__new__(cls, (k, v, a, b))
        result.gates = None if g is None else (g, beta)
        return result

    def replay_tail(self, layer, state, path, count, conv_prev, mixed, conv_idx):
        """``(state, tail [1, 3, C])``: the replayed state plus the commit's conv tail."""
        return self._run(layer, state, path, count, (conv_prev, mixed, conv_idx))

    def replay(self, layer, state, path, count):
        """The state after the window rows ``path[:count]`` in order, from ``state`` (rows read in place)."""
        return self._run(layer, state, path, count, None)[0]

    def _run(self, layer, state, path, count, tail):
        k, v, a, b = self
        gates = self.gates or (a, b)
        geo = gv._geometry(layer, 1)
        template = [
            ("InT", k.dtype),
            ("Hk", geo["Hk"]),
            ("Hv", geo["Hv"]),
            ("Dk", geo["Dk"]),
            ("Dv", geo["Dv"]),
            ("P", k.shape[1]),
        ]
        shapes, dtypes = [state.shape], [mx.float32]
        extra: list[Any] = []
        if tail is not None:
            conv_prev = tail[0]
            template.append(("C", int(conv_prev.shape[-1])))
            shapes.append(tuple(conv_prev.shape))
            dtypes.append(conv_prev.dtype)
            extra = list(tail)
        out = _kernel(self.gates is not None, tail is not None)(
            inputs=[state, layer.A_log, layer.dt_bias, k, v, *gates, path, count, *extra],
            template=template,
            grid=geo["grid"],
            threadgroup=(32, 4, 1),
            output_shapes=shapes,
            output_dtypes=dtypes,
        )
        return tuple(out)
