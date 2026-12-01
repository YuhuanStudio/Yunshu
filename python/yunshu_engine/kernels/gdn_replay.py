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

from yunshu_engine.kernels.omlx import gdn_verify_fused as gv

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
    source = source.replace("gdn_decay(pa[gi], dtb, neg_a)", "G[gi]").replace(
        "gdn_beta(pb[gi])", "BETA[gi]"
    )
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
        logger.info(
            "GDN replay kernel built (%s gates, %s)",
            "precomputed" if pre else "in-kernel",
            "with conv tail" if tail else "state only",
        )
        kernel = _KERNELS[(pre, tail)] = mx.fast.metal_kernel(
            name=name_of(base, source) if pre else base,
            input_names=[
                "state_in",
                "A_log",
                "dt_bias",
                "pk",
                "pv",
                *gates,
                "path",
                "count",
            ]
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
        result.committed = None  # (state, conv tail) of a one-row window's own commit (``window(commit=...)``)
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
            inputs=[
                state,
                layer.A_log,
                layer.dt_bias,
                k,
                v,
                *gates,
                path,
                count,
                *extra,
            ],
            template=template,
            grid=geo["grid"],
            threadgroup=(32, 4, 1),
            output_shapes=shapes,
            output_dtypes=dtypes,
        )
        return tuple(out)


# ---------------------------------------------------------------- window recurrence

_WINDOW = """
    constexpr int NK = Dk / 32;
    uint lane = thread_position_in_threadgroup.x;
    uint n = thread_position_in_grid.z;
    uint hv = n % Hv;
    uint hk = hv / (Hv / Hk);
    uint dv = thread_position_in_grid.y;
    float st0[NK];
    {
        auto s = state_in + (n * Dv + dv) * Dk + lane * NK;
        for (int i = 0; i < NK; ++i)
            st0[i] = static_cast<float>(s[i]);
    }
    float neg_a = -metal::precise::exp(static_cast<float>(A_log[hv]));
    InT dtb = dt_bias[hv];
    float lane_g = 0.0f, lane_b = 0.0f;
    if (int(lane) < T) {
        int gi = lane * Hv + hv;
        lane_g = gdn_decay(a[gi], dtb, neg_a);
        lane_b = gdn_beta(b[gi]);
    }
    float states[T][NK];
    for (int t = 0; t < T; ++t) {
        int par = parents[t];
        float st[NK];
        for (int i = 0; i < NK; ++i)
            st[i] = par < 0 ? st0[i] : states[par][i];
        float gt = simd_shuffle(lane_g, ushort(t));
        float bt = simd_shuffle(lane_b, ushort(t));
        auto kp = k + (t * Hk + hk) * Dk + lane * NK;
        auto qp = q + (t * Hk + hk) * Dk + lane * NK;
        float kv = 0.0f;
        for (int i = 0; i < NK; ++i) {
            st[i] = st[i] * gt;
            kv += st[i] * kp[i];
        }
        kv = simd_sum(kv);
        float delta = (v[(t * Hv + hv) * Dv + dv] - kv) * bt;
        float acc = 0.0f;
        for (int i = 0; i < NK; ++i) {
            st[i] = st[i] + kp[i] * delta;
            acc += st[i] * qp[i];
        }
        acc = simd_sum(acc);
        if (lane == 0)
            y[(t * Hv + hv) * Dv + dv] = static_cast<InT>(acc);
        for (int i = 0; i < NK; ++i)
            states[t][i] = st[i];
    }
"""


# A one-row window (a plain decode step) commits its only row, so the replay pass recomputes what this kernel already
# holds in registers: the recurrence's state after row 0, bit for bit the replay's (same statements, same order), and the
# conv tail [conv_prev[1], conv_prev[2], mixed[0]] copied by the same threads. One dispatch instead of two per GDN layer.
_COMMIT1 = """
    {
        auto o = state_out + (n * Dv + dv) * Dk + lane * NK;
        for (int i = 0; i < NK; ++i)
            o[i] = states[0][i];
        uint tid = (n * Dv + dv) * 32 + lane;
        if (tid < 3 * C) {
            uint j = tid / C;
            uint c = tid - j * C;
            tail_out[tid] = j < 2 ? conv_prev[(j + 1) * C + c] : mixed[c];
        }
    }
"""


def gate_values(a, b, alog, dt):
    """Decay and beta of every window row, as the replay and the window kernels compute them (the same floats)."""
    source = """
    uint gi=thread_position_in_grid.x;
    if(gi>=N)return;
    uint hv=gi%Hv;
    float neg_a=-metal::precise::exp(static_cast<float>(A_log[hv]));
    InT dtb=dt_bias[hv];
    G[gi]=gdn_decay(a[gi],dtb,neg_a);
    BETA[gi]=gdn_beta(b[gi]);
    """
    kernel = _WINDOW_KERNELS.get("gates")
    if kernel is None:
        kernel = _WINDOW_KERNELS["gates"] = mx.fast.metal_kernel(
            name=name_of("yunshu_tree_gates", source),
            input_names=["a", "b", "A_log", "dt_bias"],
            output_names=["G", "BETA"],
            source=source,
            header=gv._HELPERS,
        )
    return kernel(
        inputs=[a, b, alog, dt],
        template=[("InT", a.dtype), ("Hv", a.shape[-1]), ("N", a.size)],
        grid=(a.size, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[a.shape] * 2,
        output_dtypes=[mx.float32] * 2,
    )


_WINDOW_KERNELS: dict[Any, Any] = {}


def _window_kernel(pre: bool, commit1: bool = False) -> Any:
    key = (pre, commit1)
    kernel = _WINDOW_KERNELS.get(key)
    if kernel is not None:
        return kernel
    source = _WINDOW
    if commit1:
        kernel = mx.fast.metal_kernel(
            name=name_of("yunshu_gdn_tree_commit1", source + _COMMIT1),
            input_names=[
                "state_in",
                "A_log",
                "dt_bias",
                "q",
                "k",
                "v",
                "a",
                "b",
                "parents",
                "conv_prev",
                "mixed",
            ],
            output_names=["y", "state_out", "tail_out"],
            source=source + _COMMIT1,
            header=gv._HELPERS,
        )
    elif not pre:
        kernel = mx.fast.metal_kernel(
            name="yunshu_gdn_tree",
            input_names=[
                "state_in",
                "A_log",
                "dt_bias",
                "q",
                "k",
                "v",
                "a",
                "b",
                "parents",
            ],
            output_names=["y"],
            source=source,
            header=gv._HELPERS,
        )
    else:
        edits = {
            "gdn_decay(a[gi], dtb, neg_a)": "G[gi]",
            "gdn_beta(b[gi])": "BETA[gi]",
            "float states[T][NK];": "float states[LIVE][NK];",
            "states[par][i]": "states[read_slots[t]][i]",
            "states[t][i] = st[i];": "if (write_slots[t] >= 0) states[write_slots[t]][i] = st[i];",
            # rows past one simdgroup's lanes read their (precomputed) gates directly:
            # the same floats the shuffle would deliver, so windows up to FAST_MAX_ROWS
            "float gt = simd_shuffle(lane_g, ushort(t));": WIDE_G.format("t * Hv + hv"),
            "float bt = simd_shuffle(lane_b, ushort(t));": WIDE_B.format("t * Hv + hv"),
        }
        for old, new in edits.items():
            if source.count(old) != 1:
                raise RuntimeError("tree recurrence source changed: " + old)
            source = source.replace(old, new)
        kernel = mx.fast.metal_kernel(
            name=name_of("yunshu_tree_last_use", source),
            input_names=[
                "state_in",
                "A_log",
                "dt_bias",
                "q",
                "k",
                "v",
                "a",
                "b",
                "parents",
                "G",
                "BETA",
                "read_slots",
                "write_slots",
            ],
            output_names=["y"],
            source=source,
            header=gv._HELPERS,
        )
    _WINDOW_KERNELS[key] = kernel
    logger.info(
        "GDN window kernel built (%s gates)", "precomputed" if pre else "in-kernel"
    )
    return kernel


def window(
    layer,
    state,
    q,
    k,
    v,
    a,
    b,
    parents,
    *,
    gates=None,
    slots=None,
    live=None,
    commit=None,
):
    """The window's GDN recurrence from ``state`` along the ``parents`` tree: ``(y [1, W, Hv, Dv], GdnRows)``.

    Without ``gates`` the kernel computes each row's decay and beta itself (the tree verify). With ``gates``
    ``(g, beta)``, ``slots`` ``(read, write)`` and ``live`` (state slots kept at once) it takes them from arrays
    (the DFlash fast tree: windows up to its row cap, states of rows no later row reads are not kept)."""
    hk, hv = layer.num_k_heads, layer.num_v_heads
    dk, dv = layer.head_k_dim, layer.head_v_dim
    w = int(q.shape[1])
    template = [
        ("InT", q.dtype),
        ("Hk", hk),
        ("Hv", hv),
        ("Dk", dk),
        ("Dv", dv),
        ("T", w),
    ]
    inputs = [state, layer.A_log, layer.dt_bias, q, k, v, a, b, parents]
    if commit is not None:
        # a one-row window: also its committed state and conv tail (see _COMMIT1)
        conv_prev, mixed = commit
        y, state_out, tail = _window_kernel(False, True)(
            inputs=[*inputs, conv_prev, mixed],
            template=[*template, ("C", int(conv_prev.shape[-1]))],
            grid=(32, dv, hv),
            threadgroup=(32, 4, 1),
            output_shapes=[(1, w, hv, dv), tuple(state.shape), tuple(conv_prev.shape)],
            output_dtypes=[q.dtype, mx.float32, conv_prev.dtype],
        )
        rows = GdnRows(k, v, a, b)
        rows.committed = (state_out, tail)
        return y, rows
    if gates is not None:
        inputs += [*gates, *slots]
        template.append(("LIVE", live))
    (y,) = _window_kernel(gates is not None)(
        inputs=inputs,
        template=template,
        grid=(32, dv, hv),
        threadgroup=(32, 4, 1),
        output_shapes=[(1, w, hv, dv)],
        output_dtypes=[q.dtype],
    )
    g, beta = gates if gates is not None else (None, None)
    return y, GdnRows(k, v, a, b, g, beta)
