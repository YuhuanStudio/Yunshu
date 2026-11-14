# Upstream (inspired): ashhart/TensorFold (MIT) src/tensorfold/kernels/qwen/dense/v1/lane_qmm.py @ 34bae79a (q27_mlp_xs: SwiGLU and the down projection's group sums in one launch)
"""SwiGLU and the group sums of its output in one launch.

The dense MLP's activation (``silu(gate) * up``, one elementwise launch) and the lane
matmul's separate group-sum launch for the down projection are two dependent dispatches
on the verify chain. Here one kernel writes the activation and the per-64 sums of the
activation exactly as ``lane_qmm``'s xsum kernel adds them (each group in order from 0.0f
in one float, over the bf16 activation values), so the down projection reads the sums
from ``lane_qmm._xs_cache`` and its output is bit-identical to the two-launch path.

The activation arithmetic is probed once against the installed ``swiglu`` over every bf16
gate encoding; when no expression is bit-equal the fusion declines (None) and the caller
keeps the two launches.
"""

from __future__ import annotations

import logging
from functools import cache

import mlx.core as mx

from .tensorfold import lane_qmm as q

logger = logging.getLogger(__name__)

GROUP = 64
TG = 256  # threads per threadgroup: four 64-wide groups, one thread per element

# Candidate arithmetics of the compiled ``nn.silu(gate) * up`` (bf16 values, one rounding per
# op). ``EXP`` is substituted by metal::exp / metal::precise::exp.
_ACT_TYPED = """
        T s = (g < T(0)) ? T(1 / (1 + EXP(metal::abs(g)))) : T(1 - 1 / (1 + EXP(metal::abs(g))));
        a = (g * s) * u;
"""
_ACT_AUTO = """
        auto y = 1 / (1 + EXP(metal::abs(g)));
        T s = (g < T(0)) ? y : 1 - y;
        a = (g * s) * u;
"""
_ACT_FLOAT = """
        float gf = float(g);
        float sy = 1 / (1 + EXP(metal::abs(gf)));
        T s = T((gf < 0) ? sy : 1 - sy);
        a = (g * s) * u;
"""
_VARIANTS = (
    ("typed", _ACT_TYPED),
    ("auto", _ACT_AUTO),
    ("float", _ACT_FLOAT),
)

_SOURCE = """
    const int M = mdims[0], MP = mdims[1];
    const uint lid = thread_position_in_threadgroup.x;
    const uint e = thread_position_in_grid.x;          // element within the row
    const uint m = thread_position_in_grid.y;
    threadgroup T tile[256];
    T a = T(0);
    if (e < uint(K) && int(m) < M) {
        const uint idx = m * uint(K) + e;
        T g = G[idx];
        T u = U[idx];
ACT
        A[idx] = a;
    }
    tile[lid] = a;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((lid & 63) == 0) {
        const uint grp = e / 64;
        if (grp < uint(K / 64) && int(m) < MP) {
            float acc = 0.0f;
            if (int(m) < M) for (int i = 0; i < 64; i++) acc += float(tile[lid + uint(i)]);
            XS[grp * uint(MP) + m] = acc;
        }
    }
"""

_kernels: dict = {}


def _kernel(name: str, act: str, exp: str):
    key = (name, exp)
    if key not in _kernels:
        source = _SOURCE.replace("ACT", act.replace("EXP", exp))
        _kernels[key] = mx.fast.metal_kernel(
            name=f"yunshu_swiglu_xsum_{name}_{exp.replace('::', '_')}",
            input_names=["G", "U", "mdims"],
            output_names=["A", "XS"],
            source=source,
        )
    return _kernels[key]


def _run(name: str, act: str, exp: str, gate: mx.array, up: mx.array):
    rows, k = int(gate.shape[0]), int(gate.shape[1])
    mp = 16 * ((rows + 15) // 16)
    width = -(-k // TG) * TG
    return _kernel(name, act, exp)(
        inputs=[gate, up, q._mdims(rows, mp)],
        template=[("T", mx.bfloat16), ("K", k)],
        grid=(width, mp, 1),
        threadgroup=(TG, 1, 1),
        output_shapes=[(rows, k), (k // GROUP, mp)],
        output_dtypes=[mx.bfloat16, mx.float32],
    )


@cache
def _arithmetic() -> tuple[str, str, str] | None:
    """The (name, act, exp) bit-equal to the installed bf16 ``swiglu``, or None."""
    from mlx_vlm.models.activations import swiglu

    codes = mx.arange(65536, dtype=mx.uint32).astype(mx.uint16).view(mx.bfloat16)
    gate = mx.broadcast_to(codes[:, None], (65536, 64))
    # up values: a spread of signs and magnitudes, one per column pattern
    up_row = (mx.arange(64, dtype=mx.float32) - 31.5) * 0.37
    up = mx.broadcast_to(up_row.astype(mx.bfloat16)[None, :], gate.shape)
    expected = swiglu(gate, up)
    mx.eval(expected)
    for name, act in _VARIANTS:
        for exp in ("metal::exp", "metal::precise::exp"):
            try:
                got, _ = _run(name, act, exp, gate, up)
            except (
                Exception
            ) as err:  # a variant that does not compile is not a candidate
                logger.debug("swiglu_xsum variant %s %s: %s", name, exp, err)
                continue
            same = (got.view(mx.uint16) == expected.view(mx.uint16)) | (
                mx.isnan(got.astype(mx.float32)) & mx.isnan(expected.astype(mx.float32))
            )
            if mx.all(same).item():
                return name, act, exp
    logger.warning(
        "swiglu+xsum fusion disabled: no expression matches the installed swiglu"
    )
    return None


def available() -> bool:
    return _arithmetic() is not None


def swiglu_xsum(gate: mx.array, up: mx.array) -> tuple[mx.array, mx.array] | None:
    """``(swiglu(gate, up), group sums)`` for 2-D bf16 ``gate`` / ``up`` of equal shape, or None
    when the shape or the installed MLX arithmetic is not covered. The sums are (K / 64, MP)
    float32 like ``lane_qmm``'s xsum kernel."""
    if (
        gate.dtype != mx.bfloat16
        or up.dtype != mx.bfloat16
        or gate.shape != up.shape
        or gate.ndim != 2
    ):
        return None
    rows, k = int(gate.shape[0]), int(gate.shape[1])
    if k % GROUP or not 0 < rows <= 128:
        return None
    arith = _arithmetic()
    if arith is None:
        return None
    name, act, exp = arith
    out, xs = _run(name, act, exp, gate, up)
    return out, xs


def register(act: mx.array, xs: mx.array) -> None:
    """Hand the sums to the lane matmul that reads ``act`` (``lane_qmm`` looks them up by identity)."""
    q._xs_cache[id(act)] = (act, xs)
    while len(q._xs_cache) > 4:
        q._xs_cache.pop(next(iter(q._xs_cache)))
