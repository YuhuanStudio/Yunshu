"""``fused_experts`` (MODM item 2): gate+up+activation and down kernels behind a model's own ``SwitchGLU``.

The block keeps every family's router, score normalisation, shared expert and combine (the sparse module's own code
runs unchanged) and replaces only the module's ``switch_mlp.__call__`` for the decode / verify calls that carry fewer
than 64 routes (the count below which ``SwitchGLU`` does not sort and MLX runs one ``gather_qmv`` per route): one kernel
computes a route's gate and up rows and the activation, one kernel the down rows, both over the module's OWN indices,
each route's expert read on its own, so a row's bits do not depend on the rows beside it.

Bit-equality is the contract: the projections are MLX's ``qmv_fast`` / ``qmv`` traversal transcribed from
``kernels/omlx/moe_verify_gather`` (the header that kernel is tested against ``gather_qmm`` with); the activation is
MLX's compiled ``swiglu`` (``Sigmoid``, ``x * sigmoid(x)``, ``* up``, one bf16 rounding per op as its fused kernel makes
them) behind the bf16 rounding of the gate / up sums. Where a measured difference remains the format is refused by
``rule`` (counted), never served approximately.

Selection key (``rule``): an affine ``SwitchGLU`` + ``SwiGLU``, bf16 scales / biases, one (bits, group) for the three
projections, MLX's gather shape rule (``N % 8``, ``K % 8``, group a multiple of the values a lane reads). Anything else
keeps the module's own call, as does a call with a fused residual or (mlx-vlm) a multi-token window that carries router
weights: those run mlx-vlm's own exact fused ops.
"""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING, Any, ClassVar, cast

import mlx.core as mx

from .. import engagement, module_cache
from ..kernels import moe_prefill
from ..kernels.omlx import moe_verify_gather as gather
from .owned import base_class, own, release, unbound_class

GROUPS = (32, 64, 128)
_SHORT = "_yunshu_short_kernels"  # False: the owner keeps its own short calls


class Tune:
    # SwitchGLU sorts a call of this many routes or more (a different kernel: the module's own call runs)
    ROUTE_CAP = 64


STATS = {"calls": 0, "stock_routes": 0, "stock_shape": 0, "stock_args": 0}

_COMMON = r"""
    const int pair = int(threadgroup_position_in_grid.y);
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const size_t expert = size_t(rhs[pair]);
    const int in_vec_size_w = K_SIZE * BYTES_PER_PACK / PACK_FACTOR;
    const int in_vec_size_g = K_SIZE / GS;
    const int out_row = int(threadgroup_position_in_grid.z) * BN + int(simd_gid) * RESULTS_PER_SIMDGROUP;
    const size_t woff = expert * size_t(N_SIZE) * size_t(in_vec_size_w) + size_t(out_row) * size_t(in_vec_size_w) +
        size_t(simd_lid) * PACKS_PER_THREAD * BYTES_PER_PACK;
    const size_t soff = expert * size_t(N_SIZE) * size_t(in_vec_size_g) + size_t(out_row) * size_t(in_vec_size_g) +
        size_t(simd_lid) / SCALE_STEP_PER_THREAD;
    const device T* xp = x + size_t(pair / LHS_DIV) * K_SIZE + size_t(simd_lid) * VALUES_PER_THREAD;
    const int full_limit = FAST ? K_SIZE : K_SIZE - BLOCK_SIZE;
"""

# qmv_fast_impl / the full-tile branch of qmv_impl for one (pair, 8-row tile), gate and up rows in one pass over x
_GATEUP_BODY = r"""
    const device uint8_t* gws = (const device uint8_t*)gw + woff;
    const device uint8_t* uws = (const device uint8_t*)uw + woff;
    const device T* gsc = gs + soff;
    const device T* gbs = gb + soff;
    const device T* usc = us + soff;
    const device T* ubs = ub + soff;
    float x_thread[VALUES_PER_THREAD];
    float rg[RESULTS_PER_SIMDGROUP] = {0};
    float ru[RESULTS_PER_SIMDGROUP] = {0};
    int k = 0;
    for (; k < full_limit; k += BLOCK_SIZE) {
      float sum = load_vector<T>(xp, x_thread);
      for (int row = 0; row < RESULTS_PER_SIMDGROUP; row++) {
        rg[row] += qdot_n(gws + row * in_vec_size_w, x_thread, float(gsc[row * in_vec_size_g]),
                          float(gbs[row * in_vec_size_g]), sum, VALUES_PER_THREAD);
        ru[row] += qdot_n(uws + row * in_vec_size_w, x_thread, float(usc[row * in_vec_size_g]),
                          float(ubs[row * in_vec_size_g]), sum, VALUES_PER_THREAD);
      }
      gws += BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR;
      uws += BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR;
      gsc += BLOCK_SIZE / GS; gbs += BLOCK_SIZE / GS;
      usc += BLOCK_SIZE / GS; ubs += BLOCK_SIZE / GS;
      xp += BLOCK_SIZE;
    }
    if (!FAST) {
      const int remaining = clamp(int(K_SIZE - k - int(simd_lid) * VALUES_PER_THREAD), 0, VALUES_PER_THREAD);
      if (remaining > 0) {
        float sum = load_vector_safe<T>(xp, x_thread, remaining);
        for (int row = 0; row < RESULTS_PER_SIMDGROUP; row++) {
          rg[row] += qdot_n(gws + row * in_vec_size_w, x_thread, float(gsc[row * in_vec_size_g]),
                            float(gbs[row * in_vec_size_g]), sum, remaining);
          ru[row] += qdot_n(uws + row * in_vec_size_w, x_thread, float(usc[row * in_vec_size_g]),
                            float(ubs[row * in_vec_size_g]), sum, remaining);
        }
      }
    }
"""

# MLX's compiled swiglu: Sigmoid, x * sigmoid(x), * up, each op's result a T (bf16)
_SWIGLU_TAIL = r"""
    for (int row = 0; row < RESULTS_PER_SIMDGROUP; row++) {
      const float g = simd_sum(rg[row]);
      const float u = simd_sum(ru[row]);
      if (simd_lid == 0) {
        const T gt = static_cast<T>(g);
        const T ut = static_cast<T>(u);
        const T sg = Sigmoid()(gt);
        const T si = gt * sg;
        act[pair * N_SIZE + out_row + row] = si * ut;
      }
    }
"""

# the gate and up sums as the module's own projections return them (the activation then runs as the module's own op)
_PROJ_TAIL = r"""
    for (int row = 0; row < RESULTS_PER_SIMDGROUP; row++) {
      const float g = simd_sum(rg[row]);
      const float u = simd_sum(ru[row]);
      if (simd_lid == 0) {
        gate_out[pair * N_SIZE + out_row + row] = static_cast<T>(g);
        up_out[pair * N_SIZE + out_row + row] = static_cast<T>(u);
      }
    }
"""

_DOWN_BODY = r"""
    const device uint8_t* dws = (const device uint8_t*)dw + woff;
    const device T* dsc = ds + soff;
    const device T* dbs = db + soff;
    float x_thread[VALUES_PER_THREAD];
    float result[RESULTS_PER_SIMDGROUP] = {0};
    int k = 0;
    for (; k < full_limit; k += BLOCK_SIZE) {
      float sum = load_vector<T>(xp, x_thread);
      for (int row = 0; row < RESULTS_PER_SIMDGROUP; row++)
        result[row] += qdot_n(dws + row * in_vec_size_w, x_thread, float(dsc[row * in_vec_size_g]),
                              float(dbs[row * in_vec_size_g]), sum, VALUES_PER_THREAD);
      dws += BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR;
      dsc += BLOCK_SIZE / GS; dbs += BLOCK_SIZE / GS;
      xp += BLOCK_SIZE;
    }
    if (!FAST) {
      const int remaining = clamp(int(K_SIZE - k - int(simd_lid) * VALUES_PER_THREAD), 0, VALUES_PER_THREAD);
      if (remaining > 0) {
        float sum = load_vector_safe<T>(xp, x_thread, remaining);
        for (int row = 0; row < RESULTS_PER_SIMDGROUP; row++)
          result[row] += qdot_n(dws + row * in_vec_size_w, x_thread, float(dsc[row * in_vec_size_g]),
                                float(dbs[row * in_vec_size_g]), sum, remaining);
      }
    }
    for (int row = 0; row < RESULTS_PER_SIMDGROUP; row++) {
      const float v = simd_sum(result[row]);
      if (simd_lid == 0) y[pair * N_SIZE + out_row + row] = static_cast<T>(v);
    }
"""

_SIGMOID = r"""
struct Sigmoid {
  template <typename T>
  T operator()(T x) thread {
    auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
    return (x < 0) ? y : 1 - y;
  }
};
"""


@cache
def _kernel(kind: str, bits: int, group: int, fast: bool) -> Any:
    header = (
        gather._HEADER.replace("__BITS__", str(bits))
        .replace("__GS__", str(group))
        .replace("__FAST__", "1" if fast else "0")
        + _SIGMOID
    )
    if kind == "down":
        names = (["x", "dw", "ds", "db", "rhs"], ["y"], _COMMON + _DOWN_BODY)
    elif kind == "gateup":
        names = (
            ["x", "gw", "gs", "gb", "uw", "us", "ub", "rhs"],
            ["act"],
            _COMMON + _GATEUP_BODY + _SWIGLU_TAIL,
        )
    else:
        names = (
            ["x", "gw", "gs", "gb", "uw", "us", "ub", "rhs"],
            ["gate_out", "up_out"],
            _COMMON + _GATEUP_BODY + _PROJ_TAIL,
        )
    return mx.fast.metal_kernel(
        name=f"yunshu_fx_{kind}_b{bits}_gs{group}_{int(fast)}",
        input_names=names[0],
        output_names=names[1],
        header=header,
        source=names[2],
    )


def _layout(lin: Any) -> tuple[int, int, bool]:
    """(K, N, fast) of one expert projection as MLX's gather_qmv sees it."""
    n = int(lin.weight.shape[-2])
    k = int(lin.scales.shape[-1]) * int(lin.group_size)
    return k, n, gather.qmv_fast_layout(k, n, int(lin.bits))


def _projections(sw: Any) -> tuple[Any, Any, Any] | None:
    parts = tuple(getattr(sw, n, None) for n in ("gate_proj", "up_proj", "down_proj"))
    return None if any(p is None for p in parts) else parts  # type: ignore[return-value]


def rule(sw: Any) -> str | None:
    """Why ``sw`` (a model's ``switch_mlp``) cannot run on the kernels, or None. Pure attribute reads: no array is
    evaluated, so a refusal costs nothing at load."""
    if base_class(type(sw)).__name__ != "SwitchGLU":
        return "not-switchglu"
    if unbound_class(type(getattr(sw, "activation", None))).__name__ != "SwiGLU":
        return "activation"
    parts = _projections(sw)
    if parts is None:
        return "projections"
    formats = set()
    for lin in parts:
        if (
            getattr(lin, "scales", None) is None
            or getattr(lin, "biases", None) is None
            or "bias" in lin
        ):
            return "not-affine"
        if getattr(lin, "mode", "affine") != "affine":
            return "not-affine"
        if lin.scales.dtype != mx.bfloat16 or lin.biases.dtype != mx.bfloat16:
            return "scale-dtype"
        formats.add((int(lin.bits), int(lin.group_size)))
    if len(formats) != 1:
        return "mixed-formats"
    bits, group = formats.pop()
    if bits not in gather.ROW_BITS or group not in GROUPS:
        return "format"
    gate, up, down = parts
    if tuple(up.weight.shape) != tuple(gate.weight.shape) or int(
        down.weight.shape[0]
    ) != int(gate.weight.shape[0]):
        return "shapes"
    for lin in parts:
        k, n, fast = _layout(lin)
        values = (8 if bits in (3, 5) else (4 if bits == 6 else 32 // bits)) * (
            2 if fast else 1
        )
        if n % 8 or k % 8 or group % values:
            return "tile"
    if _layout(down)[0] != _layout(gate)[1] or _layout(down)[1] != _layout(gate)[0]:
        return "shapes"
    return None


def _run_gateup(
    xs: mx.array, inds: mx.array, sw: Any, top_k: int, fused_act: bool
) -> Any:
    gate, up = sw.gate_proj, sw.up_proj
    k, n, fast = _layout(gate)
    kern = _kernel(
        "gateup" if fused_act else "gateup_proj",
        int(gate.bits),
        int(gate.group_size),
        fast,
    )
    pairs = int(inds.shape[0])
    outs = kern(
        inputs=[
            xs,
            gate.weight,
            gate.scales,
            gate.biases,
            up.weight,
            up.scales,
            up.biases,
            inds,
        ],
        template=[("T", xs.dtype), ("K_SIZE", k), ("N_SIZE", n), ("LHS_DIV", top_k)],
        grid=(32, 2 * pairs, n // 8),
        threadgroup=(32, 2, 1),
        output_shapes=[(pairs, n)] * (1 if fused_act else 2),
        output_dtypes=[xs.dtype] * (1 if fused_act else 2),
    )
    return outs[0] if fused_act else tuple(outs)


def gateup(xs: mx.array, inds: mx.array, sw: Any, top_k: int) -> mx.array:
    """``xs`` ``[R, K]`` bf16, ``inds`` ``[R * top_k]`` uint32 -> ``[R * top_k, N]`` activated bf16 (``swiglu(gate, up)``)."""
    return _run_gateup(xs, inds, sw, top_k, True)  # type: ignore[no-any-return]


def gateup_projections(
    xs: mx.array, inds: mx.array, sw: Any, top_k: int
) -> tuple[mx.array, mx.array]:
    """The gate and up outputs alone (the module's own activation then applies): the diagnostic split of ``gateup``."""
    return _run_gateup(xs, inds, sw, top_k, False)  # type: ignore[no-any-return]


def down(act: mx.array, inds: mx.array, proj: Any) -> mx.array:
    """``act`` ``[P, N]`` bf16, ``inds`` ``[P]`` -> ``[P, D]`` bf16: each pair through its expert's down projection."""
    k, n, fast = _layout(proj)
    pairs = int(inds.shape[0])
    kern = _kernel("down", int(proj.bits), int(proj.group_size), fast)
    return kern(  # type: ignore[no-any-return]
        inputs=[act, proj.weight, proj.scales, proj.biases, inds],
        template=[("T", act.dtype), ("K_SIZE", k), ("N_SIZE", n), ("LHS_DIV", 1)],
        grid=(32, 2 * pairs, n // 8),
        threadgroup=(32, 2, 1),
        output_shapes=[(pairs, n)],
        output_dtypes=[act.dtype],
    )[0]


def experts_call(sw: Any, x: mx.array, indices: mx.array) -> mx.array:
    """``SwitchGLU``'s value for ``x`` ``[..., D]`` and ``indices`` ``[..., top_k]``: ``[..., top_k, D]``."""
    top_k = int(indices.shape[-1])
    xs = x.reshape(-1, int(x.shape[-1]))
    inds = indices.reshape(-1).astype(mx.uint32)
    y = down(gateup(xs, inds, sw, top_k), inds, sw.down_proj)
    return y.reshape(*indices.shape, int(y.shape[-1]))


class FusedSwitch:
    """Mixin of an owned ``SwitchGLU``: decode / verify calls below the sort threshold through the kernels, the rest its own call."""

    OWNED_BY: ClassVar[str] = "blocks.mlp_experts"
    # attributes of the composed SwitchGLU this mixin is combined with
    if TYPE_CHECKING:
        gate_proj: Any

    def _own_call(
        self, x: mx.array, indices: mx.array, weights: Any, shared: Any, residual: Any
    ) -> mx.array:
        base = cast(Any, super()).__call__
        if weights is None and shared is None and residual is None:
            return base(x, indices)  # type: ignore[no-any-return]
        return base(x, indices, weights, shared, residual=residual)  # type: ignore[no-any-return]

    def __call__(
        self,
        x: mx.array,
        indices: mx.array,
        weights: Any = None,
        shared: Any = None,
        residual: Any = None,
    ) -> mx.array:
        extra = weights is not None or shared is not None
        combine = getattr(
            self, "_combine", None
        )  # mlx-vlm's SwitchGLU folds weights / shared / residual itself
        if int(indices.size) >= Tune.ROUTE_CAP:
            # a long span on the grouped GEMM, for a module whose load-time self-test passed
            if not moe_prefill.certified(self):
                moe_prefill.note_decline("not_certified")
            elif residual is None and not getattr(self, "training", False):
                got = moe_prefill.switch_outputs(self, x, indices)
                if got is not None:
                    return (
                        got if combine is None else combine(got, weights, shared, None)
                    )  # type: ignore[no-any-return]
            STATS["stock_routes"] += 1
            return self._own_call(x, indices, weights, shared, residual)
        if module_cache.get(self, _SHORT) is False:
            return self._own_call(x, indices, weights, shared, residual)
        windowed = x.ndim == 3 and int(x.shape[1]) > 1
        if (
            x.dtype != mx.bfloat16
            or residual is not None
            or (extra and (combine is None or windowed))
        ):
            STATS["stock_args"] += 1
            return self._own_call(x, indices, weights, shared, residual)
        if int(x.shape[-1]) != int(self.gate_proj.scales.shape[-1]) * int(
            self.gate_proj.group_size
        ):
            STATS["stock_shape"] += 1
            return self._own_call(x, indices, weights, shared, residual)
        STATS["calls"] += 1
        engagement.count("fused_experts")
        routed = experts_call(self, x, indices)
        return routed if combine is None else combine(routed, weights, shared, None)  # type: ignore[no-any-return]


def install(language_model: Any, short: bool = True) -> dict[str, Any]:
    """Own every eligible routed-expert call of ``language_model``; ``{"fused_experts": n, "refused": {reason:
    count}}`` (both about the short kernels). A module certified for the grouped prefill is owned even when ``rule``
    refuses it. ``short`` False (a layer with its own decode / verify expert paths): own only the modules certified for the
    grouped prefill, and leave their short calls alone. A block that owns its routed span keeps its module."""
    n = 0
    refused: dict[str, int] = {}
    for holder, sw in moe_prefill.routed_modules(language_model):
        if getattr(holder, "OWNS_ROUTED_SPAN", False):
            continue
        grouped = moe_prefill.certified(sw)
        why = rule(sw) if short else None
        if why is not None:
            from .. import fallbacks

            fallbacks.record(
                "fused_experts_refused", f"{type(sw).__name__}: rule={why}"
            )
            engagement.count("fused_experts_refused")
            refused[why] = refused.get(why, 0) + 1
        fused = short and why is None  # ``rule`` limits the short kernels only
        if fused or grouped:
            n += own(sw, FusedSwitch) and fused
            module_cache.put(sw, _SHORT, fused)  # also on a module owned before
    return {"fused_experts": n, "refused": refused}


def uninstall() -> int:
    """Put the model's own class back on the switch modules this block owns (``blocks.owned.release_all`` does it too)."""
    return release(FusedSwitch.OWNED_BY)
