# Upstream (derived): Blaizzy/mlx-vlm (MIT) mlx_vlm/models/rope_utils.py and mlx_vlm/models/qwen3_5/language.py @ v0.7.12 (attention prologue / sigmoid-gate epilogue; see vendor.json)
"""Full-attention prologue and epilogue as two fused kernels (shared block, selected by structure).

An attention layer whose module has ``q_proj`` (optionally 2x wide: queries + output gate), ``k_proj``,
per-head ``q_norm`` / ``k_norm`` RMSNorms and a fused-apply MRoPE (``rotary_emb.fused_apply``) runs on the
verify / decode chain as roughly twelve dependent dispatches (q / gate split copies, q / k norms, transposed
copies, position-id copies, two rope kernels) before the attention kernel, and three after it (transpose copy,
sigmoid, multiply). This block does it in one launch each way:

``prepare_qkv``  q-norm + k-norm + MRoPE, reading the projection outputs where they lie and writing the
                 ``[B, H, L, D]`` queries and keys; the gate is not copied (``GateRef`` points into the q
                 projection output).
``gated_output`` attention output ``[B, H, L, D]`` x sigmoid(gate) -> ``[B, L, H * D]`` in one launch, with the
                 per-64 group sums of the result for the lane matmul that reads it (``o_proj``).

Every float operation is the one MLX performs, in the same order: the RMSNorm square sums follow the
per-thread order of MLX's single-row rms kernel (four reads per thread, simd sum, threadgroup sum), the rope
lines are ``mlx_vlm.models.rope_utils._mrope_apply_kernel``'s own, and the bf16 sigmoid / multiply expression is
probed once against the installed ``mx.sigmoid`` over every bf16 encoding. Anything the structure test does not
cover (other dtype, no norms, 2-D position ids, a head size the kernel does not take) returns the upstream
function's own result, so a caller never has to choose.
"""

from __future__ import annotations

import logging
from functools import cache
from typing import Any, cast

import mlx.core as mx

from yunshu_engine import engagement, fallbacks
from yunshu_engine.mrope import rows_positions

_C_ATTN_CHAIN_EPILOGUE = engagement.cheap("attn_chain.epilogue")
_C_ATTN_CHAIN_PROLOGUE = engagement.cheap("attn_chain.prologue")
_C_ATTN_CHAIN_SUMS = engagement.cheap("attn_chain.sums")

logger = logging.getLogger(__name__)

_HALF_SPLIT = "half_split"
_EVEN_ODD = "even_odd"
GROUP = 64
# Row bound of the fused row-sum / chain path: the lane matmul's own bound, kernels.tensorfold.lane_qmm.MAX_ROWS
# (128, from upstream TensorFold lane_qmm.py). More rows fall back to unfused ops.
SUM_ROWS = 128


class GateRef:
    """The output gate of a fused prologue: a view into the q projection output ``[B, L, H * 2 * D]``."""

    __slots__ = ("source", "heads", "dim")

    def __init__(self, source: mx.array, heads: int, dim: int) -> None:
        self.source = source
        self.heads = heads
        self.dim = dim

    def array(self) -> mx.array:
        """The gate ``[B, L, H * D]`` the way ``_prepare_projected_qkv`` returns it."""
        b, length, _ = self.source.shape
        _, gate = mx.split(self.source.reshape(b, length, self.heads, -1), 2, axis=-1)
        return gate.reshape(b, length, -1)


# ---------------------------------------------------------------- prologue

_PROLOGUE = """
    const uint lid = thread_position_in_threadgroup.x;
    const uint lsize = threads_per_threadgroup.x;
    const uint sg = lid / 32;
    const uint lane = lid % 32;
    const int g = int(threadgroup_position_in_grid.x);
    const int Bn = qp_shape[0];
    const int Ln = qp_shape[1];
    const int qrows = Bn * Ln * H;
    const bool is_q = g < qrows;
    const int idx = is_q ? g : g - qrows;
    const int heads = is_q ? H : HKV;
    const int h = idx % heads;
    const int bl = idx / heads;
    const int l = bl % Ln;
    const int b = bl / Ln;
    const device T* xp = is_q ? (qp + long(bl * H + h) * (2 * D)) : (kp + long(bl * HKV + h) * D);
    const device T* wp = is_q ? qw : kw;

    threadgroup float local_sums[32];
    threadgroup float local_inv[1];
    threadgroup T normed[D];

    T xv[4];
    float acc = 0.0f;
    for (int i = 0; i < 4; ++i) {
        int e = int(lid) * 4 + i;
        T v = T(0);
        if (e < D) {
            v = xp[e];
            float xf = v;
            acc += xf * xf;
        }
        xv[i] = v;
    }
    acc = simd_sum(acc);
    if (sg == 0)
        local_sums[lane] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0)
        local_sums[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        acc = simd_sum(local_sums[lane]);
        if (lane == 0)
            local_inv[0] = metal::precise::rsqrt(acc / D + eps[0]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = local_inv[0];
    for (int i = 0; i < 4; ++i) {
        int e = int(lid) * 4 + i;
        if (e < D)
            normed[e] = wp[e] * static_cast<T>(float(xv[i]) * inv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int half_dim = ROT / 2;
    const int slots = half_dim + D - ROT;
    device T* op = is_q ? (q_out + long((b * H + h) * Ln + l) * D)
                        : (k_out + long((b * HKV + h) * Ln + l) * D);
    for (int slot = int(lid); slot < slots; slot += int(lsize)) {
        if (slot >= half_dim) {
            int pass_d = ROT + slot - half_dim;
            op[pass_d] = normed[pass_d];
            continue;
        }
        int freq_idx = slot;
        int axis = int(position_selector[freq_idx]);
        float pos = static_cast<float>(position_ids[(axis * Bn + b) * Ln + l]);
        float angle = pos * static_cast<float>(inv_freq[freq_idx]);
        float c = metal::cos(angle);
        float s = metal::sin(angle);
        int d = PAIRING == 1 ? freq_idx * 2 : freq_idx;
        int pair_d = PAIRING == 1 ? d + 1 : d + half_dim;
        float a = static_cast<float>(normed[d]);
        float p = static_cast<float>(normed[pair_d]);
        op[d] = static_cast<T>(a * c - p * s);
        op[pair_d] = static_cast<T>(p * c + a * s);
    }
"""


@cache
def _prologue_kernel():
    if not mx.metal.is_available():
        return None
    return mx.fast.metal_kernel(
        name="yunshu_attn_qk_norm_rope",
        input_names=[
            "qp",
            "kp",
            "qw",
            "kw",
            "eps",
            "position_ids",
            "inv_freq",
            "position_selector",
        ],
        output_names=["q_out", "k_out"],
        source=_PROLOGUE,
    )


@cache
def _eps(value: float) -> mx.array:
    return mx.array([value], dtype=mx.float32)


def _threads(dim: int) -> int:
    """MLX's single-row rms threadgroup: one thread per four values, whole simdgroups."""
    return 32 * (-(-dim // 128))


def usable(at: Any, position_ids: Any, q_proj_output: Any, keys: Any) -> bool:
    """The attention has the fused structure (norms + fused-apply MRoPE + 3-D ids) and the kernel can run."""
    rope = getattr(at, "rotary_emb", None)
    if rope is None:
        return False
    if not getattr(rope, "fused_apply", False):
        if float(getattr(rope, "attention_scaling", 1.0)) != 1.0:
            # a scaled rope (YaRN) keeps upstream's cos/sin path: the kernel carries no attention factor
            fallbacks.record(
                "attn_prologue_scaled_rope",
                "attention prologue: scaled MRoPE (YaRN) runs upstream's cos/sin path, not the fused kernel",
            )
        return False
    q_norm, k_norm = getattr(at, "q_norm", None), getattr(at, "k_norm", None)
    if q_norm is None or k_norm is None or not isinstance(position_ids, mx.array):
        return False
    heads, kv = int(at.num_attention_heads), int(at.num_key_value_heads)
    if not isinstance(q_proj_output, mx.array) or q_proj_output.ndim != 3:
        return False
    if keys.ndim != 3:
        return False
    dim = int(keys.shape[-1]) // kv if kv else 0
    return bool(
        position_ids.ndim == 3
        and q_proj_output.dtype == mx.bfloat16
        and keys.dtype == mx.bfloat16
        and int(q_proj_output.shape[-1]) == heads * dim * 2  # gated queries
        and dim in (64, 128, 256)
        and q_norm.weight.shape == (dim,)
        and k_norm.weight.shape == (dim,)
        and q_norm.weight.dtype == mx.bfloat16
        and k_norm.weight.dtype == mx.bfloat16
        and getattr(q_norm, "eps", None) == getattr(k_norm, "eps", None)
        and int(rope.dim) <= dim
        and int(rope.dim) % 2 == 0
        and _prologue_kernel() is not None
    )


def qk_norm_rope(
    at: Any, q_proj_output: mx.array, keys: mx.array, position_ids: mx.array
):
    """``(queries [B, H, L, D], keys [B, Hkv, L, D])``: both RMS-normed and rotated in one launch."""
    rope = at.rotary_emb
    b, length, _ = q_proj_output.shape
    position_ids = rows_positions(position_ids, b)
    heads, kv = int(at.num_attention_heads), int(at.num_key_value_heads)
    dim = int(keys.shape[-1]) // kv
    tg = _threads(dim)
    groups = b * length * (heads + kv)
    pairing = 1 if getattr(rope, "pairing", _HALF_SPLIT) == _EVEN_ODD else 0
    q_out, k_out = _prologue_kernel()(
        inputs=[
            q_proj_output,
            keys,
            at.q_norm.weight,
            at.k_norm.weight,
            _eps(float(at.q_norm.eps)),
            position_ids,
            rope.inv_freq,
            rope.position_selector,
        ],
        template=[
            ("T", mx.bfloat16),
            ("D", dim),
            ("H", heads),
            ("HKV", kv),
            ("ROT", int(rope.dim)),
            ("PAIRING", pairing),
        ],
        grid=(tg * groups, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(b, heads, length, dim), (b, kv, length, dim)],
        output_dtypes=[mx.bfloat16, mx.bfloat16],
    )
    return q_out, k_out


def prepare_qkv(at: Any, q_proj_output, keys, values, cache, position_ids):
    """``at._prepare_projected_qkv(q, k, v, cache, position_ids, None, None)`` in one launch.

    Returns ``(queries, keys, values, gate, None)``; ``gate`` is a ``GateRef`` when the fused path ran (pass it
    to ``gated_output``), else the upstream function's own gate array."""
    if not usable(at, position_ids, q_proj_output, keys):
        return at._prepare_projected_qkv(
            q_proj_output, keys, values, cache, position_ids, None, None
        )
    b, length, _ = q_proj_output.shape
    heads, kv = int(at.num_attention_heads), int(at.num_key_value_heads)
    if not _C_ATTN_CHAIN_PROLOGUE[0]:
        logger.info(
            "attention prologue fused (q/k norm + MRoPE, one launch): %d heads, %d kv heads, head dim %d",
            heads,
            kv,
            int(keys.shape[-1]) // kv,
        )
    _C_ATTN_CHAIN_PROLOGUE[0] += 1
    queries, k_out = qk_norm_rope(at, q_proj_output, keys, position_ids)
    values = values.reshape(b, length, kv, -1).transpose(0, 2, 1, 3)
    if cache is not None:
        k_out, values = cache.update_and_fetch(k_out, values)
    gate = GateRef(q_proj_output, heads, int(queries.shape[-1]))
    return queries, k_out, values, gate, None


# ---------------------------------------------------------------- epilogue

# candidate arithmetics of the compiled ``mx.sigmoid`` (one bf16 rounding per op); ``EXP`` is substituted
_SIG_AUTO = """
        auto y = 1 / (1 + EXP(metal::abs(gv)));
        T sg = (gv < T(0)) ? y : 1 - y;
"""
_SIG_TYPED = """
        T sg = (gv < T(0)) ? T(1 / (1 + EXP(metal::abs(gv)))) : T(1 - 1 / (1 + EXP(metal::abs(gv))));
"""
_SIG_FLOAT = """
        float gf = float(gv);
        float sy = 1 / (1 + EXP(metal::abs(gf)));
        T sg = T((gf < 0) ? sy : 1 - sy);
"""
_SIGMOIDS = (("auto", _SIG_AUTO), ("typed", _SIG_TYPED), ("float", _SIG_FLOAT))

_EPILOGUE = """
    const int Bn = o_shape[0];
    const int Ln = o_shape[2];
    const int M = Bn * Ln;
    const int K = H * D;
    const uint lid = thread_position_in_threadgroup.x;
    const uint e = thread_position_in_grid.x;
    const int m = int(thread_position_in_grid.y);
    threadgroup T tile[256];
    T a = T(0);
    if (e < uint(K) && m < M) {
        const int b = m / Ln;
        const int l = m % Ln;
        const int h = int(e) / D;
        const int d = int(e) % D;
        T ov = o[((b * H + h) * Ln + l) * D + d];
        T gv = qp[(long(m) * H + h) * (2 * D) + D + d];
SIGMOID
        a = ov * sg;
        act[long(m) * K + long(e)] = a;
    }
    if (SUMS) {
        tile[lid] = a;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((lid & 63) == 0) {
            const int grp = int(e) / 64;
            if (grp < K / 64 && m < MP) {
                float acc = 0.0f;
                if (m < M) for (int i = 0; i < 64; i++) acc += float(tile[lid + uint(i)]);
                xs[grp * MP + m] = acc;
            }
        }
    }
"""

_epilogues: dict = {}
TG = 256


def _epilogue_kernel(name: str, sigmoid: str, exp: str):
    key = (name, exp)
    if key not in _epilogues:
        source = _EPILOGUE.replace("SIGMOID", sigmoid.replace("EXP", exp))
        _epilogues[key] = mx.fast.metal_kernel(
            name=f"yunshu_attn_gate_{name}_{exp.replace('::', '_')}",
            input_names=["o", "qp"],
            output_names=["act", "xs"],
            source=source,
        )
    return _epilogues[key]


def _run_epilogue(
    name: str,
    sigmoid: str,
    exp: str,
    out: mx.array,
    qp: mx.array,
    sums: bool,
):
    b, heads, length, dim = (int(s) for s in out.shape)
    m, k = b * length, heads * dim
    mp = 16 * ((m + 15) // 16)
    width = -(-k // TG) * TG
    act, xs = _epilogue_kernel(name, sigmoid, exp)(
        inputs=[out, qp],
        template=[
            ("T", mx.bfloat16),
            ("H", heads),
            ("D", dim),
            ("MP", mp),
            ("SUMS", 1 if sums else 0),
        ],
        grid=(width, mp if sums else m, 1),
        threadgroup=(TG, 1, 1),
        output_shapes=[(b, length, k), (k // GROUP if sums else 1, mp if sums else 1)],
        output_dtypes=[mx.bfloat16, mx.float32],
    )
    return act, xs


@cache
def _arithmetic() -> tuple[str, str, str] | None:
    """The (name, sigmoid, exp) bit-equal to the installed bf16 ``out * mx.sigmoid(gate)``, or None."""
    if not mx.metal.is_available():
        return None
    heads, dim, length = 16, 256, 16
    codes = mx.arange(65536, dtype=mx.uint32).astype(mx.uint16).view(mx.bfloat16)
    gate = codes.reshape(1, length, heads, dim)
    q = mx.zeros_like(gate)
    qp = mx.concatenate([q, gate], axis=-1).reshape(1, length, heads * dim * 2)
    base = (mx.arange(dim, dtype=mx.float32) - 127.5) * 0.173
    out = (
        mx.broadcast_to(base[None, None, None, :], (1, heads, length, dim))
        * (1 + mx.arange(length, dtype=mx.float32)[None, None, :, None] * 0.31)
    ).astype(mx.bfloat16)
    expected = out.transpose(0, 2, 1, 3).reshape(1, length, -1) * mx.sigmoid(
        gate.reshape(1, length, -1)
    )
    mx.eval(out, qp, expected)
    for name, sigmoid in _SIGMOIDS:
        for exp in ("metal::exp", "metal::precise::exp"):
            try:
                got, _ = _run_epilogue(name, sigmoid, exp, out, qp, False)
            except (
                Exception
            ) as err:  # a variant that does not compile is not a candidate
                logger.debug("attn epilogue variant %s %s: %s", name, exp, err)
                continue
            same = (got.view(mx.uint16) == expected.view(mx.uint16)) | (
                mx.isnan(got.astype(mx.float32)) & mx.isnan(expected.astype(mx.float32))
            )
            if mx.all(same).item():
                return name, sigmoid, exp
    logger.warning(
        "attention epilogue fusion disabled: no expression matches mx.sigmoid"
    )
    return None


def epilogue_available() -> bool:
    return _arithmetic() is not None


def _sums_wanted(consumer: Any, rows: int, width: int) -> bool:
    """The lane matmul that reads the result takes its group sums from the cache (sum reuse on)."""
    from ..kernels import arming
    from . import linear as ll

    return bool(
        isinstance(consumer, ll.LaneLinear)
        and arming.sum_reuse()
        and not arming.stock_rows()
        and consumer.group_size == GROUP
        and consumer.input_dims == width
        and "bias" not in consumer
        and width % GROUP == 0
        and 0 < rows <= SUM_ROWS
    )


def gated_output(out: mx.array, gate: Any, *, consumer: Any = None) -> mx.array:
    """``out.transpose(0, 2, 1, 3).reshape(B, L, -1) * mx.sigmoid(gate)``.

    ``gate`` is a ``GateRef`` (one fused launch) or an array (the unfused ops). ``consumer`` is the linear
    that reads the result (``o_proj``): when it is a lane projection with sum reuse on, the launch also writes
    the per-64 group sums and hands them to the lane matmul, which then skips its own sums launch."""
    if (
        isinstance(gate, GateRef)
        and out.dtype == mx.bfloat16
        and out.ndim == 4
        and int(out.shape[1]) == gate.heads
        and int(out.shape[3]) == gate.dim
        and gate.source.dtype == mx.bfloat16
        and epilogue_available()
    ):
        arith = _arithmetic()
        assert arith is not None
        b, heads, length, dim = (int(s) for s in out.shape)
        want = _sums_wanted(consumer, b * length, heads * dim)
        if not _C_ATTN_CHAIN_EPILOGUE[0]:
            logger.info(
                "attention epilogue fused (transpose + sigmoid gate%s, one launch)",
                " + o_proj group sums" if want else "",
            )
        _C_ATTN_CHAIN_EPILOGUE[0] += 1
        act, xs = _run_epilogue(*arith, out, gate.source, want)
        if want:
            from ..kernels import swiglu_xsum

            swiglu_xsum.register(act, xs)
            _C_ATTN_CHAIN_SUMS[0] += 1
        return cast(mx.array, act)
    gate_array = gate.array() if isinstance(gate, GateRef) else gate
    b, _, length, _ = out.shape
    fallback: mx.array = out.transpose(0, 2, 1, 3).reshape(b, length, -1) * mx.sigmoid(
        gate_array
    )
    return fallback
