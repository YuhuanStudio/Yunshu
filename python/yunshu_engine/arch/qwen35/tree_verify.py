# Upstream (inspired): ashhart/TensorFold (MIT) src/tensorfold/kernels/qwen/dense/v1/lane_tree.py @ 34bae79a
"""Tree-shaped speculative verify for the Qwen3.5 family (bit-exact per path).

A *window* is the pending token (row 0, the root) plus draft nodes whose
``parents`` are earlier rows. One forward runs every row; each row gets exactly
the arithmetic a one-token decode step would give it after the tokens on its
root path, so the accepted path equals plain greedy decode token for token:

- **Projections / MLP / norms**: the batch-invariant projections (``<= 8`` rows)
  are row-independent, so the window is just rows.
- **RoPE**: row position is ``n0 + depth`` (not the row index).
- **Attention**: keys live in the cache at ``n0 + row``. A row attends to the
  prefix ``0 .. n0 - 1`` plus its own ancestors *as if they sat at* ``n0 + j``.
  The ragged tile kernel splits keys into fixed 512-key chunks whose partial
  softmax states merge in chunk order; chunks below the window's first chunk
  are shared by every row (one launch for all rows), the chunk(s) holding the
  window are recomputed per row from a gathered copy whose key ``j`` is the
  row's ``j``-th ancestor, and a merge kernel combines the two sets in chunk
  order. Same kernel, same operands, same order: same bits as a decode step.
- **Gated DeltaNet**: the 4-tap causal convolution reads each row's last three
  ancestor inputs (the fused prework kernel with one row per batch entry), and
  the recurrence starts each row from its parent's state (a tree variant of the
  fused verify kernel with identical per-step arithmetic). After the walk the
  accepted path's rows are replayed onto the start state (the replay kernel the
  chain verify uses) and the conv state is rebuilt from the path's inputs.

Rows must be in parent-before-child order. ``tree_forward`` never touches the
GDN caches and appends the window's keys to the attention caches;
``tree_commit`` keeps the accepted path (compacting its keys to ``n0 + j``),
``tree_abort`` drops the window.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, cast

import mlx.core as mx

from yunshu_engine import gpu_window
from yunshu_engine.arch.qwen35.kernels.omlx import qwen35_gdn_prework as gp
from yunshu_engine.arch.qwen35.kernels.omlx import qwen35_gdn_verify_fused as gv
from yunshu_engine.arch.qwen35.kernels.omlx import qwen35_verify_qmm as vq
from yunshu_engine.blocks import attn_chain
from yunshu_engine.blocks import kv as ragged_kv
from yunshu_engine.kernels import ragged_attention as ra

logger = logging.getLogger(__name__)

MAX_ROWS = 32  # lane projections (<= 128 rows), the fused GDN kernels (<= 32), the tile kernel's token groups
NARROW_ROWS = (
    8  # without lane projections only the sg8 / packed kernels' window is row-invariant
)
# The fast tree's windows (FastShape, fast_glue). Its GDN kernels read gates past 32 rows,
# and a FastShape chain of 33-64 rows at 2K is bit-equal to one-row decode on every row
# (2026-10-22, probe_wide_verify --fast fast_chain, job 1022-030549; the earlier mismatch was
# the MTP chain verify, another path). It costs 90-100 ms at 32K against 71 ms at 32 rows
# (a third 16-row projection block), which a 48-row copy round does not earn back on the
# 32K code trace (~1.4%), so the limit stays 32.
FAST_MAX_ROWS = 64  # 2026-11-02: fast_chain bit-equal to one-row decode at 32/48/64 rows at 32K (probe_wide_verify job 1102-065136); the chain verify stays at 32 (not bit-equal past it)
FUSED_ROWS = FAST_MAX_ROWS  # fast-tree windows up to this width take the fused attention (one shared-prefix launch)
CK = ra.CHUNK


def _tree_tail_capacity(live_keys: int) -> int:
    """Physical tail rows covering every live 64-key tile."""
    return ((live_keys + 63) // 64) * 64


class TreeShape:
    """Parent structure of a window (host side) with its cached index tables."""

    def __init__(self, parents):
        self.parents = tuple(int(p) for p in parents)
        w = len(self.parents)
        if w < 1 or self.parents[0] != -1:
            raise ValueError("tree window: row 0 is the root (parent -1)")
        depths = [0]
        paths = [[0]]
        for r in range(1, w):
            p = self.parents[r]
            if not 0 <= p < r:
                raise ValueError("tree window: parents must precede children")
            depths.append(depths[p] + 1)
            paths.append(paths[p] + [r])
        self.width = w
        self.depths = depths
        self.paths = paths
        self.max_depth = max(depths)
        self.is_chain = self.parents == tuple(range(-1, w - 1))
        self.dynamic = False
        self._arrays: dict[str, mx.array] = {}

    def _const(self, name: str, make: Callable[[], mx.array]) -> mx.array:
        arr = self._arrays.get(name)
        if arr is None:
            arr = self._arrays[name] = make()
        return arr

    def parents_array(self) -> mx.array:
        return self._const("parents", lambda: mx.array(self.parents, dtype=mx.int32))

    def path_table(self) -> mx.array:
        """[W, max_depth + 1]: row ``r``'s ``j``-th ancestor (``j <= depth``), 0 padded."""

        def make():
            rows = [p + [0] * (self.max_depth + 1 - len(p)) for p in self.paths]
            return mx.array(rows, dtype=mx.int32)

        return self._const("paths", make)

    def depth_array(self) -> mx.array:
        return self._const("depth", lambda: mx.array(self.depths, dtype=mx.int32))

    def conv_index(self) -> mx.array:
        """[W * 3]: per row, its last three conv inputs in ``[state (3); window (W)]``."""

        def make():
            out = []
            for path in self.paths:
                seq = [0, 1, 2] + [3 + r for r in path[:-1]]
                out += seq[-3:]
            return mx.array(out, dtype=mx.int32)

        return self._const("conv", make)


class DynamicShape:
    """A window whose parents are only known on the GPU (``parents`` [W] int32,
    root -1, parents before children): the index tables are computed by array
    ops, so the verify graph builds before the draft tree is read back.
    ``max_depth`` bounds the tree's depth (host side, sizes the tail gather)."""

    dynamic = True
    is_chain = False

    def __init__(self, parents: mx.array, max_depth: int):
        self.width = int(parents.shape[0])
        self.max_depth = int(max_depth)
        self._parents = parents.astype(mx.int32)
        w = self.width
        up = mx.maximum(self._parents, 0)  # the root points at itself
        anc = [mx.arange(w, dtype=mx.int32)]
        for _ in range(self.max_depth):
            anc.append(mx.take(up, anc[-1]))
        self._anc = mx.stack(anc)  # [maxd + 1, W]: k-th ancestor of each row
        depth = mx.zeros((w,), dtype=mx.int32)
        cur = mx.arange(w, dtype=mx.int32)
        for _ in range(self.max_depth):
            step = (mx.take(self._parents, cur) >= 0).astype(mx.int32)
            depth = depth + step
            cur = mx.take(up, cur)
        self._depth = depth
        self.depths = None

    def parents_array(self) -> mx.array:
        return self._parents

    def depth_array(self) -> mx.array:
        return self._depth

    def path_table(self) -> mx.array:
        """[W, max_depth + 1]: row ``r``'s ``j``-th ancestor (``j <= depth``)."""
        j = mx.arange(self.max_depth + 1, dtype=mx.int32)[None]  # [1, M]
        k = mx.maximum(self._depth[:, None] - j, 0)  # [W, M]
        rows = mx.arange(self.width, dtype=mx.int32)[:, None]
        return self._anc[k, rows]

    def conv_index(self) -> mx.array:
        """[W * 3] as ``TreeShape.conv_index``."""
        out = []
        for m in (3, 2, 1):  # oldest to newest of the last three inputs
            from_window = 3 + self._anc[min(m, self.max_depth)]
            from_state = 3 + self._depth - m
            use_window = self._depth >= m
            out.append(mx.where(use_window, from_window, from_state))
        return mx.stack(out, axis=1).reshape(-1)


@dataclass
class TreeResult:
    shape: TreeShape
    n0: int
    hidden: mx.array | None  # [1, W, D] final-norm hidden (None: a commit-only result)
    captured: list = field(default_factory=list)  # [1, W, D] per captured layer
    records: dict = field(default_factory=dict)  # layer index -> record


# ── recurrence: a tree variant of the fused verify kernel ───────────────────

_TREE_GDN = """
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

_KERNELS: dict = {}


def _gdn_kernel():
    kernel = _KERNELS.get("gdn")
    if kernel is None:
        kernel = _KERNELS["gdn"] = mx.fast.metal_kernel(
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
            source=_TREE_GDN,
            header=gv._HELPERS,
        )
    return kernel


_REPLAY_PATH = (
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


def _replay_tail_kernel():
    kernel = _KERNELS.get("replay_tail")
    if kernel is None:
        kernel = _KERNELS["replay_tail"] = mx.fast.metal_kernel(
            name="yunshu_gdn_replay_path_tail",
            input_names=[
                "state_in",
                "A_log",
                "dt_bias",
                "pk",
                "pv",
                "pa",
                "pb",
                "path",
                "count",
                *TAIL_INPUTS,
            ],
            output_names=["state_out", "tail_out"],
            source=_REPLAY_PATH + _TAIL_COPY,
            header=gv._HELPERS,
        )
    return kernel


def replay_path_tail(
    layer, state, rows, path_arr, count_arr, conv_prev, mixed, conv_idx
):
    """``replay_path`` plus the conv tail: ``(state, tail [1, 3, C])``."""
    pk, pv, pa, pb = rows
    geo = gv._geometry(layer, 1)
    out, tail = _replay_tail_kernel()(
        inputs=[
            state,
            layer.A_log,
            layer.dt_bias,
            pk,
            pv,
            pa,
            pb,
            path_arr,
            count_arr,
            conv_prev,
            mixed,
            conv_idx,
        ],
        template=[
            ("InT", pk.dtype),
            ("Hk", geo["Hk"]),
            ("Hv", geo["Hv"]),
            ("Dk", geo["Dk"]),
            ("Dv", geo["Dv"]),
            ("P", pk.shape[1]),
            *tail_template(conv_prev),
        ],
        grid=geo["grid"],
        threadgroup=(32, 4, 1),
        output_shapes=[state.shape, tuple(conv_prev.shape)],
        output_dtypes=[mx.float32, conv_prev.dtype],
    )
    return out, tail


def _replay_kernel():
    kernel = _KERNELS.get("replay")
    if kernel is None:
        kernel = _KERNELS["replay"] = mx.fast.metal_kernel(
            name="yunshu_gdn_replay_path",
            input_names=[
                "state_in",
                "A_log",
                "dt_bias",
                "pk",
                "pv",
                "pa",
                "pb",
                "path",
                "count",
            ],
            output_names=["state_out"],
            source=_REPLAY_PATH,
            header=gv._HELPERS,
        )
    return kernel


def replay_path(layer, state, rows, path_arr, count_arr):
    """The state after the window rows ``path_arr[:count]`` in order, from
    ``state`` (the verify kernel's per-step arithmetic, rows read in place)."""
    pk, pv, pa, pb = rows
    geo = gv._geometry(layer, 1)
    (out,) = _replay_kernel()(
        inputs=[state, layer.A_log, layer.dt_bias, pk, pv, pa, pb, path_arr, count_arr],
        template=[
            ("InT", pk.dtype),
            ("Hk", geo["Hk"]),
            ("Hv", geo["Hv"]),
            ("Dk", geo["Dk"]),
            ("Dv", geo["Dv"]),
            ("P", pk.shape[1]),
        ],
        grid=geo["grid"],
        threadgroup=(32, 4, 1),
        output_shapes=[state.shape],
        output_dtypes=[mx.float32],
    )
    return out


def _gdn_layer(
    verifier, layer, x, cache, shape: TreeShape, *, projected=None, project_output=True
):
    """One GDN layer over the window; returns the out-projection output and
    the record ``tree_commit`` needs."""
    w = shape.width
    mixed, z, b, a = (
        verifier._linears(
            (layer.in_proj_qkv, layer.in_proj_z, layer.in_proj_b, layer.in_proj_a), x
        )
        if projected is None
        else projected
    )
    dtype = x.dtype
    hk, hv = layer.num_k_heads, layer.num_v_heads
    dk, dv = layer.head_k_dim, layer.head_v_dim
    conv_prev = cache[0]
    state = cache[1]
    if state is None:
        state = mx.zeros((1, hv, dv, dk), dtype=mx.float32)
    c_dim = mixed.shape[-1]
    prework = getattr(shape, "gdn_prework", None)
    if prework is not None:
        # fast tree: the conv window is gathered inside the prework kernel
        q, k, v = prework(mixed, conv_prev, layer)
    else:
        seq = mx.concatenate([conv_prev, mixed], axis=1)[0]  # [3 + W, C]
        windows = mx.take(seq, shape.conv_index(), axis=0).reshape(w, 3, c_dim)
        inv = dk**-0.5
        q, k, v, _ = gp.gdn_prework_fused(
            mixed.reshape(w, 1, c_dim),
            windows,
            layer.conv1d.weight,
            mx.array(inv * inv, dtype=dtype),
            mx.array(inv, dtype=dtype),
            hk,
            hv,
            dk,
            dv,
        )
    q = q.reshape(1, w, hk, dk)
    k = k.reshape(1, w, hk, dk)
    v = v.reshape(1, w, hv, dv)
    a = a.reshape(1, w, hv)
    b = b.reshape(1, w, hv)
    fast_forward = getattr(shape, "gdn_forward", None)
    if fast_forward is not None:
        y, rows = fast_forward(layer, state, q, k, v, a, b)
    else:
        (y,) = _gdn_kernel()(
            inputs=[
                state,
                layer.A_log,
                layer.dt_bias,
                q,
                k,
                v,
                a,
                b,
                shape.parents_array(),
            ],
            template=[
                ("InT", dtype),
                ("Hk", hk),
                ("Hv", hv),
                ("Dk", dk),
                ("Dv", dv),
                ("T", w),
            ],
            grid=(32, dv, hv),
            threadgroup=(32, 4, 1),
            output_shapes=[(1, w, hv, dv)],
            output_dtypes=[dtype],
        )
        rows = (k, v, a, b)
    z = z.reshape(1, w, hv, dv)
    from yunshu_engine.blocks import linear as lane_linear

    if (
        getattr(shape, "fast_glue", False)
        and lane_linear.sum_reuse_enabled()
        and dtype == mx.bfloat16
        and dv == 128
    ):
        # the out projection's group sums come out of the same kernel
        from yunshu_engine import tree_glue

        out = tree_glue.norm_gate_lane(y, z, layer.norm, hv)
    else:
        out, sums = gv._norm_gate_kernel(layer.norm.eps)(
            inputs=[y, z, layer.norm.weight],
            template=[("InT", dtype)],
            grid=(32, w * hv, 1),
            threadgroup=(32, 8, 1),
            output_shapes=[(1, w, hv * dv), (w, hv * dv // 64)],
            output_dtypes=[dtype, mx.float32],
        )
        vq.register_group_sums(out, sums)
    record = ("gdn", layer, state, conv_prev, mixed, rows)
    return (verifier._linear(layer.out_proj, out) if project_output else out), record


# ── attention ───────────────────────────────────────────────────────────────

_MERGE2 = """
    const uint lane = thread_index_in_simdgroup;
    const uint r = threadgroup_position_in_grid.y;             // node * H + head
    constexpr int DPL = D / 32;
    const uint node = r / H, h = r % H;
    const int nkeys = lengths[node];
    const int nc = min(NC, max(0, (nkeys + CK - 1) / CK));
    float m = -INFINITY, l = 0.0f, o[DPL];
    for (int i = 0; i < DPL; i++) o[i] = 0.0f;
    for (int c = 0; c < nc; c++) {                             // chunk order
        const bool shared = c < CS;
        const int64_t row = shared ? ((int64_t)startsA[node] + c) * H + h
                                   : ((int64_t)startsB[node] + (c - CS)) * H + h;
        const float mc = shared ? PMA[row] : PMB[row];
        if (mc == -INFINITY) continue;
        const float lc = shared ? PLA[row] : PLB[row];
        const float nm = max(m, mc);
        const float f1 = fast::exp(m - nm), f2 = fast::exp(mc - nm);
        l = l * f1 + lc * f2;
        for (int i = 0; i < DPL; i++) {
            const float po = shared ? POA[row * D + lane * DPL + i] : POB[row * D + lane * DPL + i];
            o[i] = o[i] * f1 + po * f2;
        }
        m = nm;
    }
    device bfloat16_t* dst = out + ((int64_t)h * W + node) * D + lane * DPL;
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    for (int i = 0; i < DPL; i++) dst[i] = static_cast<bfloat16_t>(o[i] * inv);
"""


def _merge_kernel():
    kernel = _KERNELS.get("merge")
    if kernel is None:
        kernel = _KERNELS["merge"] = mx.fast.metal_kernel(
            name="yunshu_tree_attn_merge",
            input_names=[
                "POA",
                "PMA",
                "PLA",
                "POB",
                "PMB",
                "PLB",
                "startsA",
                "startsB",
                "lengths",
            ],
            output_names=["out"],
            source=_MERGE2,
        )
    return kernel


def _tile_partials(q_fused, keys, values, lengths, slots, scale, plan, t_tokens, nc):
    """The tile kernel's partial launch (``ragged_decode_attention``'s tile
    branch) on a work list ``plan`` = ``ra._work_list(...)``: returns PO, PM,
    PL and the per-(row, token) first slot."""
    hkv, cap, d = int(keys.shape[1]), int(keys.shape[2]), int(keys.shape[3])
    h = int(q_fused.shape[2]) // 8 * hkv
    g = h // hkv
    work, wstart, nslot = plan
    po, pm, pl, _vz = ra._kernel("tile")(
        inputs=[q_fused, keys, values, lengths, slots, scale, work, wstart],
        template=[
            ("D", d),
            ("G", g),
            ("T", t_tokens),
            ("H", h),
            ("HKV", hkv),
            ("CAP", cap),
            ("CK", CK),
            ("NC", nc),
            ("WL", True),
        ],
        grid=(256, hkv * int(work.size), 1),
        threadgroup=(256, 1, 1),
        output_shapes=[
            (nslot * h * d,),
            (nslot * h,),
            (nslot * h,),
            # VZ: one zero-padded V step per (row, KV head)
            (int(lengths.size) * hkv * 64 * d,),
        ],
        output_dtypes=[mx.float32, mx.float32, mx.float32, mx.bfloat16],
    )
    return po, pm, pl, wstart


def _fuse_tokens(q, hkv, g, tokens):
    """[B, H, T, D] -> the tile kernel's [B, HKV, 8 * G, D] (row = t * G + g)."""
    bsz, _, t, d = q.shape
    f = q.reshape(bsz, hkv, g, t, d).transpose(0, 1, 3, 2, 4)
    if t < 8:
        f = mx.pad(f, [(0, 0), (0, 0), (0, 8 - t), (0, 0), (0, 0)])
    return mx.contiguous(f.reshape(bsz, hkv, 8 * g, d))


_SCALES: dict = {}
_ZEROS: dict = {}


def _scale_array(scale: float) -> mx.array:
    arr = _SCALES.get(scale)
    if arr is None:
        arr = _SCALES[scale] = mx.array([float(scale)], dtype=mx.float32)
    return arr


def _zeros(shape, dtype):
    key = (shape, dtype)
    arr = _ZEROS.get(key)
    if arr is None:
        if len(_ZEROS) > 32:
            _ZEROS.clear()
        arr = _ZEROS[key] = mx.zeros(shape, dtype=dtype)
    return arr


class RoundContext:
    """Tables of one window at one position, built once and shared by every
    attention layer of the forward. A dynamic shape sizes its work lists for
    the deepest possible row (rows shorter than that skip their empty chunks
    from their true lengths, which are arrays)."""

    def __init__(self, shape, n0: int):
        w = shape.width
        self.shape, self.n0 = shape, n0
        self.cstar = n0 // CK
        self.tail_start = self.cstar * CK
        self.ntail = (n0 + shape.max_depth - self.tail_start) // CK + 1
        self.nc_total = self.cstar + self.ntail
        self.m = n0 - self.tail_start
        self.win_idx = shape.path_table().reshape(-1)
        self.slots_b = mx.arange(w, dtype=mx.int32)
        if shape.dynamic:
            depth = shape.depth_array()
            worst = n0 + shape.max_depth + 1 - self.tail_start
            self.local_arr = n0 + depth + 1 - self.tail_start
            self.abs_lengths = n0 + depth + 1
            self.plan_b = ra._work_list((worst,) * w, 1, self.ntail, True)
        else:
            local = [n0 + dep + 1 - self.tail_start for dep in shape.depths]
            self.local_arr = mx.array(local, dtype=mx.int32)
            self.abs_lengths = mx.array(
                [n0 + dep + 1 for dep in shape.depths], dtype=mx.int32
            )
            self.plan_b = ra._work_list(tuple(local), 1, self.ntail, True)
        if self.cstar:
            # shared chunks, one tile launch per 8 consecutive tokens (the
            # kernel's fused token rows; a group's last token sees ``off``
            # fewer window keys than the window's last)
            self.slot0 = mx.array([0], dtype=mx.int32)
            self.groups_a = []
            bases, base = [], 0
            for lo in range(0, w, ra.TILE_TOKENS):
                tg = min(ra.TILE_TOKENS, w - lo)
                length = self.tail_start + lo + tg - 1
                nc = -(-length // CK)
                plan = ra._work_list((length,), tg, nc, True)
                self.groups_a.append(
                    (lo, tg, mx.array([length], dtype=mx.int32), nc, plan)
                )
                bases.append(plan[1] + base)
                base += plan[2]
            self.starts_a = bases[0] if len(bases) == 1 else mx.concatenate(bases)
        self.meta = mx.array([n0, self.tail_start, self.m], dtype=mx.int32)
        self.pos = None


class _DequantRows:
    """``rows[idx]`` of an int8 cache's ``[HKV, CAP, D]`` codes, dequantized: the same index applies to
    the codes and to the scales (the index never touches the last axis)."""

    def __init__(self, codes: mx.array, scales: mx.array):
        self.codes, self.scales = codes, scales

    def __getitem__(self, idx):
        from yunshu_engine.kernels.int8_kv import dequantize_kv

        return dequantize_kv(self.codes[idx], self.scales[idx])


# Hooks for the int8 tree-attention kernels. ``None`` means "not installed": an int8 row cache then
# raises instead of silently falling back to a dequantized copy (the reference below is test-only).
#
# tile_partials_q8(q_fused, keys, k_scales, values, v_scales, lengths, slots, scale, plan, t_tokens, nc)
#   -> (po, pm, pl, wstart)
#   Same arguments, layouts, chunking (CK = 512 keys per chunk, 64-key steps), work list ``plan`` and
#   outputs as ``_tile_partials``; ``keys`` / ``values`` are int8 [1, HKV, CAP, D] codes and ``k_scales`` /
#   ``v_scales`` fp16 [1, HKV, CAP, D / 32]. Required result: bit-identical to
#   ``_tile_partials(q_fused, dequantize_kv(keys, k_scales), dequantize_kv(values, v_scales), ...)``
#   with dequantize_kv(code, scale) = bfloat16(float(code) * float(scale)) (kernels/int8_kv.py).
# tree_attention_fused_q8(queries, keys, k_scales, values, v_scales, shape, rc, scale_arr, dims)
#   Same contract against ``_tree_attention_fused`` on the dequantized buffers.
TILE_PARTIALS_Q8: Any = None
TREE_ATTENTION_FUSED_Q8: Any = None


def int8_kernels_installed() -> bool:
    return TILE_PARTIALS_Q8 is not None and TREE_ATTENTION_FUSED_Q8 is not None


def require_int8_kernels() -> None:
    """int8 KV on the DFlash / plain-verify batch needs the int8 tree-attention kernels."""
    if not int8_kernels_installed():
        raise RuntimeError(
            "YUNSHU_KV_PRECISION=int8: the int8 tree-attention kernels are not installed "
            "(tree_verify.TILE_PARTIALS_Q8 / TREE_ATTENTION_FUSED_Q8); refusing to serve int8 KV with a "
            "fallback. Use bf16, or an engine build that ships the kernels."
        )


def _tile_partials_q8(
    q_fused, keys, k_scales, values, v_scales, lengths, slots, scale, plan, t_tokens, nc
):
    if TILE_PARTIALS_Q8 is None:
        raise RuntimeError("int8 KV: the int8 tile kernel is not installed")
    return TILE_PARTIALS_Q8(
        q_fused,
        keys,
        k_scales,
        values,
        v_scales,
        lengths,
        slots,
        scale,
        plan,
        t_tokens,
        nc,
    )


def _tree_attention_fused_q8(
    queries, keys, k_scales, values, v_scales, shape, rc, scale_arr, dims
):
    if TREE_ATTENTION_FUSED_Q8 is None:
        raise RuntimeError(
            "int8 KV: the int8 fused tree-attention kernel is not installed"
        )
    return TREE_ATTENTION_FUSED_Q8(
        queries, keys, k_scales, values, v_scales, shape, rc, scale_arr, dims
    )


def tile_partials_q8_reference(
    q_fused, keys, k_scales, values, v_scales, lengths, slots, scale, plan, t_tokens, nc
):
    """TEST ONLY: the contract of ``TILE_PARTIALS_Q8``, by dequantizing the whole buffer in-graph and running
    the bf16 tile kernel. Slow (a full bf16 copy per call); never installed as a fallback."""
    from yunshu_engine.kernels.int8_kv import dequantize_kv

    return _tile_partials(
        q_fused,
        dequantize_kv(keys, k_scales),
        dequantize_kv(values, v_scales),
        lengths,
        slots,
        scale,
        plan,
        t_tokens,
        nc,
    )


def tree_attention_fused_q8_reference(
    queries, keys, k_scales, values, v_scales, shape, rc, scale_arr, dims
):
    """TEST ONLY: the contract of ``TREE_ATTENTION_FUSED_Q8`` (dequantize in-graph, bf16 fused kernel)."""
    from yunshu_engine.kernels.int8_kv import dequantize_kv

    return _tree_attention_fused(
        queries,
        dequantize_kv(keys, k_scales),
        dequantize_kv(values, v_scales),
        shape,
        rc,
        scale_arr,
        dims,
    )


def tree_attention_int8_reference(queries, cache, scale, shape, n0, rc=None):
    """TEST ONLY: ``tree_attention`` over an int8 row cache computed as the bf16 kernel over the cache's
    dequantized buffers (``Int8KVCache.dequantized``). The int8 kernels must reproduce this bit for bit."""
    from types import SimpleNamespace

    keys, values = cache.dequantized()
    return tree_attention(
        queries, SimpleNamespace(keys=keys, values=values), scale, shape, n0, rc
    )


def tree_attention(
    queries: mx.array,
    cache: Any,
    scale: float,
    shape: TreeShape,
    n0: int,
    rc: RoundContext | None = None,
) -> mx.array:
    """Attention of the window's rows (``queries`` [1, H, W, D], keys already
    appended at ``n0 + row``) with each row seeing the prefix and its own
    ancestors at logical positions ``n0 + j``. Returns [1, H, W, D] bf16."""
    w = shape.width
    rc = rc or RoundContext(shape, n0)
    keys, values = cache.keys, cache.values
    k_scales = getattr(
        cache, "k_scales", None
    )  # int8 row cache: codes + fp16 group scales
    q8 = k_scales is not None
    v_scales = cache.v_scales if q8 else None
    if keys.shape[2] % 64:
        pad = [
            (0, 0),
            (0, 0),
            (0, ragged_kv._round_up(keys.shape[2]) - keys.shape[2]),
            (0, 0),
        ]
        cache.keys = keys = mx.pad(keys, pad)
        cache.values = values = mx.pad(values, pad)
        if q8:
            assert (
                k_scales is not None and v_scales is not None
            )  # q8 is k_scales is not None
            cache.k_scales = k_scales = mx.pad(k_scales, pad)
            cache.v_scales = v_scales = mx.pad(v_scales, pad)
    _, h, _, d = (int(s) for s in queries.shape)
    hkv = int(keys.shape[1])
    g = h // hkv
    cstar, tail_start, ntail, m = rc.cstar, rc.tail_start, rc.ntail, rc.m
    scale_arr = _scale_array(scale)
    if getattr(shape, "fast_glue", False) and w <= FUSED_ROWS:
        if q8:
            fused_q8_out: mx.array = _tree_attention_fused_q8(
                queries,
                keys,
                k_scales,
                values,
                v_scales,
                shape,
                rc,
                scale_arr,
                (h, hkv, d),
            )
            return fused_q8_out
        fused_out: mx.array = _tree_attention_fused(
            queries, keys, values, shape, rc, scale_arr, (h, hkv, d)
        )
        return fused_out

    # shared chunks 0 .. cstar - 1: every row sees them whole
    if cstar:
        parts = [
            (
                _tile_partials_q8(
                    _fuse_tokens(queries[:, :, lo : lo + tg], hkv, g, tg),
                    keys,
                    k_scales,
                    values,
                    v_scales,
                    len_arr,
                    rc.slot0,
                    scale_arr,
                    plan,
                    tg,
                    nc,
                )
                if q8
                else _tile_partials(
                    _fuse_tokens(queries[:, :, lo : lo + tg], hkv, g, tg),
                    keys,
                    values,
                    len_arr,
                    rc.slot0,
                    scale_arr,
                    plan,
                    tg,
                    nc,
                )
            )[:3]
            for lo, tg, len_arr, nc, plan in rc.groups_a
        ]
        if len(parts) == 1:
            po_a, pm_a, pl_a = parts[0]
        else:
            po_a, pm_a, pl_a = (
                mx.concatenate(list(x)) for x in zip(*parts, strict=True)
            )
        starts_a = rc.starts_a
    else:
        po_a = pm_a = pl_a = _zeros((1,), mx.float32)
        starts_a = _zeros((w,), mx.int32)

    # window chunk(s): one row per node over a gathered copy of the tail
    # Keep CK-sized partials and their reduction order, but only materialize
    # complete 64-key tiles containing live keys. The tile kernel's last load
    # still begins at the same address; masked CK padding needs no backing rows.
    cap2 = _tree_tail_capacity(m + shape.max_depth + 1)
    if q8:  # the window / tail rows are dequantized into the bf16 tail copy
        assert k_scales is not None and v_scales is not None
        hkv_keys = _DequantRows(keys[0], k_scales[0])
        hkv_vals = _DequantRows(values[0], v_scales[0])
    else:
        hkv_keys = keys[0]  # [HKV, CAP, D]
        hkv_vals = values[0]
    win_k = (
        mx.take(hkv_keys[:, n0 : n0 + w], rc.win_idx, axis=1)
        .reshape(hkv, w, shape.max_depth + 1, d)
        .transpose(1, 0, 2, 3)
    )
    win_v = (
        mx.take(hkv_vals[:, n0 : n0 + w], rc.win_idx, axis=1)
        .reshape(hkv, w, shape.max_depth + 1, d)
        .transpose(1, 0, 2, 3)
    )
    parts_k, parts_v = [], []
    if m:
        parts_k.append(
            mx.broadcast_to(hkv_keys[None, :, tail_start:n0], (w, hkv, m, d))
        )
        parts_v.append(
            mx.broadcast_to(hkv_vals[None, :, tail_start:n0], (w, hkv, m, d))
        )
    parts_k.append(win_k)
    parts_v.append(win_v)
    fill = cap2 - m - (shape.max_depth + 1)
    if fill:
        z = _zeros((w, hkv, fill, d), mx.bfloat16 if q8 else keys.dtype)
        parts_k.append(z)
        parts_v.append(z)
    tail_k = mx.concatenate(parts_k, axis=2)
    tail_v = mx.concatenate(parts_v, axis=2)
    q_b = queries[0].reshape(hkv, g, w, d).transpose(2, 0, 1, 3)  # [W, HKV, G, D]
    q_b = q_b[:, :, None]  # [W, HKV, 1, G, D]
    q_b = mx.pad(q_b, [(0, 0), (0, 0), (0, 7), (0, 0), (0, 0)]).reshape(
        w, hkv, 8 * g, d
    )
    po_b, pm_b, pl_b, starts_b = _tile_partials(
        mx.contiguous(q_b),
        tail_k,
        tail_v,
        rc.local_arr,
        rc.slots_b,
        scale_arr,
        rc.plan_b,
        1,
        ntail,
    )
    (out,) = _merge_kernel()(
        inputs=[po_a, pm_a, pl_a, po_b, pm_b, pl_b, starts_a, starts_b, rc.abs_lengths],
        template=[
            ("D", d),
            ("H", h),
            ("W", w),
            ("NC", rc.nc_total),
            ("CK", CK),
            ("CS", cstar),
        ],
        grid=(32, w * h, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(1, h, w, d)],
        output_dtypes=[mx.bfloat16],
    )
    return cast(mx.array, out)


_SHARED: dict = {}


def shared_plan_lists(tail_start: int, groups: int):
    """Work list of the one shared-prefix launch that serves every 8-token group.

    Each group is a batch row of the tile kernel and all read key row 0, so the
    prefix K/V is streamed once per layer instead of once per group. A group's
    ``length`` is its last token's key count plus its pad to 8 tokens, which
    keeps every real token's causal limit (``length - (7 - t)``) unchanged.
    Items run chunk-major, group-minor: the groups' threadgroups for one
    chunk are launched back to back and share its cache lines."""
    lengths = [tail_start + 7 + 8 * g for g in range(groups)]
    nc = tail_start // CK  # the merge reads only the shared chunks (c < cstar)
    items, starts, total, cmax = [], [], 0, []
    for n in lengths:
        counts = [min(nc, max(0, -(-(n - (7 - t)) // CK))) for t in range(8)]
        for count in counts:
            starts.append(total)
            total += count
        cmax.append(max(counts))
    for c in range(max(cmax)):
        items += [b * nc + c for b in range(groups) if c < cmax[b]]
    return lengths, nc, items or [0], starts, max(total, 1)


def _shared_plan(tail_start: int, groups: int):
    key = (tail_start, groups, CK)
    hit = _SHARED.get(key)
    if hit is None:
        lengths, nc, items, starts, total = shared_plan_lists(tail_start, groups)
        hit = (
            mx.array(lengths, dtype=mx.int32),
            mx.zeros((groups,), dtype=mx.int32),
            (
                mx.array(items, dtype=mx.int32),
                mx.array(starts, dtype=mx.int32),
                total,
            ),
            nc,
        )
        if len(_SHARED) > 8:
            _SHARED.clear()
        _SHARED[key] = hit
    return hit


def _add_rms(shape, h, r, norm):
    """Residual add + RMSNorm. The fast tree's lane projections take their
    input group sums from the norm kernel, which saves one launch per norm."""
    from yunshu_engine import tree_glue
    from yunshu_engine.blocks import linear as lane_linear

    if (
        getattr(shape, "fast_glue", False)
        and lane_linear.sum_reuse_enabled()
        and h.dtype == mx.bfloat16
        and h.shape[-1] <= 8192
    ):
        return tree_glue.add_rms_lane(h, r, norm)
    return vq.add_rms_norm(h, r, norm)


def _tree_attention_fused(
    queries,
    keys,
    values,
    shape,
    rc,
    scale_arr,
    dims,
    *,
    shared_partials=None,
    tail_kv=None,
):
    """``tree_attention`` with the query layouts, the per-row key/value tails and
    the partial tables built by one kernel each instead of a chain of copies, and
    the shared prefix read once for all of the window's 8-token groups (one launch,
    chunk-major; a launch per group re-reads the whole prefix from DRAM, about 3 ms
    a group at 32K over 16 layers). Same values, same partials, same merge order.

    ``shared_partials`` (``_tile_partials`` without the K / V arguments) and ``tail_kv`` (keys, values,
    meta for the tail copy) let an int8 cache supply its own prefix kernel and a dequantized tail slice."""
    from yunshu_engine import tree_glue

    h, hkv, d = dims
    w = shape.width
    cstar, ntail, m = rc.cstar, rc.ntail, rc.m
    groups = -(-w // ra.TILE_TOKENS)
    q_a, q_b = tree_glue.fuse_queries(queries, hkv, groups)
    cap2 = _tree_tail_capacity(m + shape.max_depth + 1)
    if shared_partials is None:

        def shared_partials(q, lengths, slots, scale, plan, t_tokens, nc):
            return _tile_partials(
                q, keys, values, lengths, slots, scale, plan, t_tokens, nc
            )

    tail_keys, tail_values, tail_meta = tail_kv or (keys, values, rc.meta)
    tail_k, tail_v = tree_glue.tail_copy(
        tail_keys,
        tail_values,
        rc.win_idx,
        tail_meta,
        width=w,
        depth_rows=shape.max_depth + 1,
        cap2=cap2,
    )
    if cstar and groups >= 2:
        lengths, slots, plan, nc = _shared_plan(rc.tail_start, groups)
        po_a, pm_a, pl_a, _ = shared_partials(
            q_a, lengths, slots, scale_arr, plan, 8, nc
        )
        starts_a = plan[1]
    elif cstar:
        _lo, tg, len_arr, nc, plan = rc.groups_a[0]
        po_a, pm_a, pl_a, _ = shared_partials(
            q_a, len_arr, rc.slot0, scale_arr, plan, tg, nc
        )
        starts_a = plan[1]
    else:
        po_a = pm_a = pl_a = _zeros((1,), mx.float32)
        starts_a = _zeros((w,), mx.int32)
    po_b, pm_b, pl_b, starts_b = _tile_partials(
        q_b,
        tail_k,
        tail_v,
        rc.local_arr,
        rc.slots_b,
        scale_arr,
        rc.plan_b,
        1,
        ntail,
    )
    (out,) = _merge_kernel()(
        inputs=[po_a, pm_a, pl_a, po_b, pm_b, pl_b, starts_a, starts_b, rc.abs_lengths],
        template=[
            ("D", d),
            ("H", h),
            ("W", w),
            ("NC", rc.nc_total),
            ("CK", CK),
            ("CS", cstar),
        ],
        grid=(32, w * h, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(1, h, w, d)],
        output_dtypes=[mx.bfloat16],
    )
    return out


def supported(language_model: Any) -> bool:
    """Tile kernel present, dense Qwen3.5 layers the fused GDN kernels take (a miss is counted)."""
    from yunshu_engine import fallbacks

    ok = _supported(language_model)
    if not ok:
        fallbacks.record(
            "tree_verify_unsupported", "dense Qwen3.5 tree verify not available"
        )
    return ok


def _supported(language_model: Any) -> bool:
    if not ra.tile_ready():
        return False
    try:
        from mlx_vlm.models.qwen3_5 import language as q35
    except ImportError:  # pragma: no cover
        return False
    inner = getattr(language_model, "model", None)
    if not isinstance(inner, q35.Qwen3_5Model):
        return False
    if not gv._PATCHED:
        return False
    from yunshu_engine.kernels import batch_invariant

    if not batch_invariant.is_installed():
        return False
    for layer in inner.layers:
        if layer.is_linear:
            g = layer.linear_attn
            if g.head_k_dim != 128 or g.head_v_dim != 128 or g.conv_kernel_size != 4:
                return False
        else:
            a = layer.self_attn
            if a.head_dim != 256 or a.num_attention_heads // a.num_key_value_heads > 8:
                return False
    return True


# ── the forward ─────────────────────────────────────────────────────────────


def lane_projections(lm: Any) -> bool:
    """The decoder's projections are row-invariant at any row count: ``LaneLinear``, or plain
    floating-point ``nn.Linear`` (an unquantized checkpoint), which the verifier runs one token at a
    time (``batch_invariant.exact_rows``: the decode GEMV for every row of a window, so a row's bits
    do not depend on the window width).

    One projection ``lane_linear.convert`` could not read (FP16 scales, an unsupported
    width) stays a QuantizedLinear, whose sg8 arithmetic matches decode only up to 8 rows.
    """
    import mlx.nn as nn

    from yunshu_engine.blocks.linear import LaneLinear

    if getattr(lm, "_yunshu_lane_skipped", 0):
        return False
    layer = lm.model.layers[0]
    proj = layer.linear_attn.in_proj_qkv if layer.is_linear else layer.self_attn.q_proj
    return isinstance(proj, LaneLinear) or type(proj) is nn.Linear


def lane_ready(lm: Any, cache: list) -> bool:
    """The prompt cache is the single-row lane layout ``tree_forward`` reads."""
    return ragged_kv._lane_length(cache[lm.model.fa_idx]) is not None


def _rope_delta(lm) -> int:
    delta = getattr(lm, "_rope_deltas", None)
    if delta is None:
        return 0
    return int(delta.reshape(-1)[0].item())


# Debug stage timer (YUNSHU_DEBUG_TREE_PROFILE): evaluates after every stage, so the
# split is exact per stage but the total is longer than the pipelined real round.
PROFILE: dict[str, float] = {"rounds": 0}


def _profile_on() -> bool:
    from yunshu_engine import settings

    return bool(settings.get("YUNSHU_DEBUG_TREE_PROFILE"))


def _tick(name: str, arrays, t0: float) -> float:
    import time

    mx.eval(arrays)
    now = time.perf_counter()
    PROFILE[name] = PROFILE.get(name, 0.0) + (now - t0) * 1000

    count = gpu_window.stage_end()
    if count:
        key = name[:-3] + "_disp" if name.endswith("_ms") else name + "_disp"
        PROFILE[key] = PROFILE.get(key, 0.0) + count
    return now


def window_positions(shape: TreeShape, base) -> mx.array:
    """The mRoPE position ids ``[3, 1, W]`` of the window, materialized once per forward.

    A broadcast view is not row-contiguous, so every fused rope launch of every attention layer copied it
    again (one extra dispatch each); the copy happens once here."""
    w = shape.width
    if shape.dynamic:
        pos = mx.broadcast_to((base + shape.depth_array())[None, None], (3, 1, w))
        return mx.contiguous(pos)
    return mx.array([[[base + d for d in shape.depths]]] * 3, dtype=mx.int32).reshape(
        3, 1, w
    )


def _tree_forward(
    lm,
    tokens: mx.array,
    shape: TreeShape,
    cache: list,
    capture_ids=(),
    *,
    verifier=None,
    rope_delta: int | None = None,
) -> TreeResult:
    """Run the window through the decoder. ``tokens`` [1, W]. ``rope_delta`` is the row's
    mRoPE decode offset (a media prompt's ``rope_deltas``); None reads the model's own."""
    from mlx_vlm.models.qwen3_5 import language as q35

    verifier = q35._EXACT_SPECULATIVE_VERIFIER if verifier is None else verifier
    model = lm.model
    w = shape.width
    limit = FAST_MAX_ROWS if getattr(shape, "fast_glue", False) else MAX_ROWS
    if w > limit:
        raise ValueError(f"tree window of {w} rows (limit {limit})")
    if w > NARROW_ROWS and not lane_projections(lm):
        raise ValueError(f"tree window of {w} rows needs the lane projections")
    n0 = ragged_kv._lane_length(cache[model.fa_idx])
    if n0 is None:
        raise ValueError("tree verify needs the single-row lane cache")
    base = n0 + (_rope_delta(lm) if rope_delta is None else int(rope_delta))
    pos = window_positions(shape, base)
    rc = RoundContext(shape, n0)
    h = model.embed_tokens(tokens)
    res = TreeResult(shape=shape, n0=n0, hidden=h)
    capture = set(capture_ids)
    layers = model.layers
    nxt_norm = {i: layers[i + 1].input_layernorm for i in range(len(layers) - 1)}
    normed = layers[0].input_layernorm(h)
    prof = _profile_on()
    if prof:
        import time

        PROFILE["rounds"] += 1
        mx.eval(h, normed)

        gpu_window.stage_begin()
        t0 = time.perf_counter()
    for i, (layer, c) in enumerate(zip(layers, cache, strict=True)):
        if layer.is_linear:
            r, rec = _gdn_layer(verifier, layer.linear_attn, normed, c, shape)
            if prof:
                t0 = _tick("gdn_mixer_ms", r, t0)
        else:
            at = layer.self_attn
            q, k, v = verifier._linears((at.q_proj, at.k_proj, at.v_proj), normed)
            queries, _k, _v, gate, _ = attn_chain.prepare_qkv(at, q, k, v, c, pos)
            if prof:
                # projections + RoPE + KV append, then the tree attention over the KV alone
                t0 = _tick("attention_proj_ms", (queries, gate), t0)
            out = tree_attention(queries, c, at.scale, shape, n0, rc)
            if prof:
                t0 = _tick("attention_kv_ms", out, t0)
            out = attn_chain.gated_output(out, gate, consumer=at.o_proj)
            r = verifier._linear(at.o_proj, out)
            rec = ("kv",)
            if prof:
                t0 = _tick("attention_ms", r, t0)
        res.records[i] = rec
        # fused residual add + RMSNorm (bit-exact to the separate ops)
        post = layer.post_attention_layernorm
        if vq._add_rms_eligible(h, r, post):
            h, normed, _ = _add_rms(shape, h, r, post)
        else:
            h = h + r
            normed = post(h)
        if prof:
            t0 = _tick("residual_norm_ms", normed, t0)
        ff = verifier._feed_forward(layer.mlp, normed)
        if prof:
            t0 = _tick("mlp_ms", ff, t0)
        nxt = nxt_norm.get(i)
        if nxt is not None and vq._add_rms_eligible(h, ff, nxt):
            h, normed, _ = _add_rms(shape, h, ff, nxt)
        else:
            h = h + ff
            if nxt is not None:
                normed = nxt(h)
        if prof:
            t0 = _tick("residual_norm_ms", (h, normed), t0)
        if i in capture:
            res.captured.append(h)
        # Submit the unchanged graph while later layers are being built. The
        # first layer starts the drafter/verify dependency promptly; four-layer
        # chunks avoid a separate submission for every decoder layer.
        if not prof and (i == 0 or (i + 1) % 4 == 0) and i + 1 < len(layers):
            try:
                mx.async_eval(h, normed)
                if i == 0:
                    gpu_window.mark("verify_first")
            except BaseException:
                # Early evaluation can fail before the round loop receives
                # TreeResult. Restore appended KV lengths here in that case.
                tree_abort(cache, res)
                raise
    res.hidden = model.norm(h)
    if prof:
        _tick("final_norm_ms", res.hidden, t0)
    return res


def tree_forward(*args, **kwargs) -> TreeResult:
    """Run one window; the group-sum table registered by the layers is
    per-forward state, so drop it afterwards. Without this a thread-local table
    kept every round's hidden arrays (and their Metal events) alive for the
    life of the server."""
    try:
        return _tree_forward(*args, **kwargs)
    finally:
        vq.clear_group_sums()


def compact_kv(caches: list, src: mx.array, n0: int, m: int) -> None:
    """Move the accepted window rows ``src`` to ``n0 + 1 .. n0 + m - 1`` in every cache.

    The gathers are evaluated before the writes. A write whose source array is
    still referenced by a pending gather cannot reuse the buffer, so MLX copies
    the whole key/value buffer (16 ms per round at 64K context); with the
    gathered rows already materialized the write updates the buffer in place.
    """
    rows = []
    for c in caches:
        gathered = [mx.take(c.keys, src, axis=2), mx.take(c.values, src, axis=2)]
        if (
            getattr(c, "k_scales", None) is not None
        ):  # int8: codes move with their scales (no re-quantizing)
            gathered += [
                mx.take(c.k_scales, src, axis=2),
                mx.take(c.v_scales, src, axis=2),
            ]
        rows.append(tuple(gathered))
    mx.async_eval(rows)
    for c, got in zip(caches, rows, strict=True):
        c.keys[..., n0 + 1 : n0 + m, :] = got[0]
        c.values[..., n0 + 1 : n0 + m, :] = got[1]
        if len(got) == 4:
            c.k_scales[..., n0 + 1 : n0 + m, :] = got[2]
            c.v_scales[..., n0 + 1 : n0 + m, :] = got[3]


def conv_tail(conv_prev, mixed, path, conv_idx, tail_idx):
    """The conv state after committing ``path``: its last three inputs. With three or more
    committed rows they all come from the window, so one gather replaces the concatenation of
    the old tail with the window plus a gather (same values, one dispatch fewer per layer)."""
    if tail_idx is not None:
        return mx.take(mixed[0], tail_idx, axis=0)[None]
    seq = mx.concatenate([conv_prev, mixed], axis=1)[0]
    return mx.take(seq, conv_idx, axis=0)[None]


def prepare_tree_commit(
    res: TreeResult, path_arr: mx.array, count_arr: mx.array
) -> dict:
    """Build GDN replay/tail outputs before readback, without advancing live caches.

    The caller may install these only when emission kept the entire GPU-walked
    path. A stop/length cut uses the ordinary host-path commit instead. Unsupported
    replay layouts remain on the ordinary path, with identical arithmetic.
    """
    tail_src = mx.concatenate([mx.arange(3, dtype=mx.int32), 3 + path_arr])
    conv_idx = tail_src[count_arr[0] + mx.arange(3, dtype=mx.int32)]
    prepared = {}
    for i, rec in res.records.items():
        if rec[0] == "kv":
            continue
        _, layer, state, conv_prev, mixed, rows = rec
        if not tail_fits(layer, conv_prev, mixed):
            continue
        fused = getattr(rows, "replay_tail", None)
        if fused is None and not hasattr(rows, "replay"):
            prepared[i] = replay_path_tail(
                layer, state, rows, path_arr, count_arr, conv_prev, mixed, conv_idx
            )
        elif fused is not None:
            prepared[i] = fused(
                layer, state, path_arr, count_arr, conv_prev, mixed, conv_idx
            )
    return prepared


def tree_commit(
    lm, cache: Any, res: TreeResult, path: list[int], *, prepared: dict | None = None
) -> None:
    """Keep the window rows in ``path`` (root first, each row a child of the
    previous one): the caches end as if those tokens had been decoded one by one."""
    from mlx_vlm.models.qwen3_5 import language as q35

    prof = _profile_on()
    if prof:
        import time

        t_commit = time.perf_counter()
    w, n0, m = res.shape.width, res.n0, len(path)
    path_arr = mx.array(path + [0] * (w - m), dtype=mx.int32)
    count_arr = mx.array([m], dtype=mx.int32)
    conv_idx = mx.array(([0, 1, 2] + [3 + r for r in path])[-3:], dtype=mx.int32)
    tail_idx = mx.array(path[-3:], dtype=mx.int32) if len(path) >= 3 else None
    compact = path != list(range(m))
    if compact:
        src = mx.array([n0 + r for r in path[1:]], dtype=mx.int32)
    kv_caches = [cache[i] for i, rec in res.records.items() if rec[0] == "kv"]
    if compact and m > 1 and kv_caches:
        compact_kv(kv_caches, src, n0, m)
    for i, rec in res.records.items():
        c = cache[i]
        if rec[0] == "kv":
            c.trim(w - m)
        else:
            _, layer, state, conv_prev, mixed, rows = rec
            c._omlx_gdn_pending = None
            if prepared is not None and i in prepared:
                c[1], c[0] = prepared[i]
                if hasattr(c, "advance"):
                    c.advance(m)
                    q35._qwen3_5_advance_lengths_info(c, m)
                continue
            fused = getattr(rows, "replay_tail", None)
            if fused is None and not hasattr(rows, "replay"):
                fused = replay_path_tail
                fused_args: tuple[Any, ...] = (layer, state, rows, path_arr, count_arr)
            else:
                fused_args = (layer, state, path_arr, count_arr)
            if fused is not None and tail_fits(layer, conv_prev, mixed):
                c[1], c[0] = fused(*fused_args, conv_prev, mixed, conv_idx)
            else:
                replay = getattr(rows, "replay", None)
                c[1] = (
                    replay(layer, state, path_arr, count_arr)
                    if replay is not None
                    else replay_path(layer, state, rows, path_arr, count_arr)
                )
                c[0] = conv_tail(conv_prev, mixed, path, conv_idx, tail_idx)
            if hasattr(c, "advance"):
                c.advance(m)
                q35._qwen3_5_advance_lengths_info(c, m)
    if prof:
        _tick("commit_ms", [c.state for c in cache if hasattr(c, "state")], t_commit)


DECODE_STEP_CAP = 2048  # tokens of attention-cache headroom reserved at a time


def reserve_decode(cache: list, tokens: int) -> int:
    """Grow the attention caches by up to ``tokens`` rows at a time while decoding.

    mlx-lm's KVCache grows 256 rows at a time and each growth concatenates (copies) the
    whole cache: at 32K a reply paid ~25-60 ms every 256 tokens (tf110 1021c trace), four
    times that at 128K. One growth per ``DECODE_STEP_CAP`` rows instead; the headroom is
    at most 2048 rows (64 KB each on Qwen3.8-27B). Contents are unchanged. Returns the
    step set (0 when no cache takes it)."""
    from mlx_lm.models.cache import KVCache

    step = min(DECODE_STEP_CAP, max(256, -(-int(tokens) // 256) * 256))
    count = 0
    for c in cache:
        if type(c) is KVCache or getattr(c, "k_scales", None) is not None:
            c.step = step
            count += 1
    return step if count else 0


def tree_abort(cache: list, res: TreeResult) -> None:
    """Drop the window: attention caches lose its keys, GDN caches never changed."""
    for i, rec in res.records.items():
        if rec[0] == "kv":
            cache[i].trim(res.shape.width)


__all__ = [
    "DECODE_STEP_CAP",
    "reserve_decode",
    "FAST_MAX_ROWS",
    "MAX_ROWS",
    "TreeResult",
    "TreeShape",
    "supported",
    "tree_abort",
    "tree_attention",
    "tree_commit",
    "tree_forward",
]
