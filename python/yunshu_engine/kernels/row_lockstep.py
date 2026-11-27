# Upstream (inspired): ml-explore/mlx mlx/backend/metal/kernels/gemv.h (MIT), the one-row GEMV accumulation order (see vendor.json)
"""Decode rows in lockstep through shared dense projections (generic layer).

``GenericBatch`` runs each row's own upstream forward (its own cache, attention, norms), so a projection's weights are read
once per row. Here the rows run as greenlets on the one MLX thread; a row that reaches an eligible dense projection parks,
and when every live row has parked at the same module one multi-row GEMV reads the weight once for all of them.

Row invariance and identity with the one-row call: stock ``x(1,K) @ W.T`` is MLX's ``GEMVKernel`` (bn=1, sn=32, tn=4): lane l of
a simdgroup accumulates k = i*128 + 4*l + {0..3} in float, in that order, then ``simd_shuffle_down`` halves (16..1), lane 0 rounds
to bf16. ``rows_matmul`` repeats that arithmetic per row beside one weight read, so each row's bits equal the one-row stock call
for any row count (measured bit-equal on gemma-4 e4b's real shapes, scripts/research/rowgemv_probe.py). A row alone in the call takes
the stock path. Projections it cannot take (quantized, biased, K not a multiple of 128, more than one position) stay stock.
"""

from __future__ import annotations

import contextvars
import logging
from collections.abc import Callable
from typing import Any

import mlx.core as mx

from . import select

try:
    import greenlet
except ImportError:  # pragma: no cover - a declared dependency
    greenlet = None

logger = logging.getLogger(__name__)


_cell: list | None = None


def _engaged() -> list:
    """The engagement counter of a shared projection call (``row_lockstep``): one count per call that served two or more rows."""
    global _cell
    if _cell is None:
        from .. import engagement

        _cell = engagement.cheap("row_lockstep")
    return _cell


MAX_ROWS = 8
BM = 4  # simdgroups per threadgroup (the arithmetic does not depend on it)
TM = 4  # output columns per simdgroup
STATS = {
    "shared_calls": 0,
    "rows_shared": 0,
    "stock_calls": 0,
    "q_shared_calls": 0,
    "q_rows_shared": 0,
    "q_declined": 0,
    "switch_shared_calls": 0,
    "switch_rows_shared": 0,
    "switch_stock_calls": 0,
}
NOT_PARKED: Any = object()  # intercept_module: the call is not parked, run it stock
LOG_EVERY = 20000  # shared calls between counter lines
_RUN: _Lockstep | None = None
_KERNELS: dict[tuple[int, int, int, bool], Any] = {}


def kernel_source(rows: int, bias: bool = False) -> str:
    add = " + static_cast<float>(b[out_row + t])" if bias else ""
    return f"""
    constexpr int R = {rows};
    constexpr int TM_ = {TM};
    uint tg = threadgroup_position_in_grid.x;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    int n_out = N_;
    int k_in = K_;
    int out_row = (int(tg) * {BM} + int(sg)) * TM_;
    if (out_row >= n_out) return;
    out_row = out_row + TM_ <= n_out ? out_row : n_out - TM_;
    float acc[R][TM_];
    for (int r = 0; r < R; r++) for (int t = 0; t < TM_; t++) acc[r][t] = 0.0f;
    int n_iter = k_in / 128;
    int bn = int(lane) * 4;
    for (int i = 0; i < n_iter; i++) {{
        float v[R][4];
        for (int r = 0; r < R; r++)
            for (int j = 0; j < 4; j++) v[r][j] = static_cast<float>(x[r * k_in + bn + j]);
        for (int t = 0; t < TM_; t++) {{
            bfloat16_t inter[4];
            for (int j = 0; j < 4; j++) inter[j] = w[(out_row + t) * k_in + bn + j];
            for (int r = 0; r < R; r++)
                for (int j = 0; j < 4; j++) acc[r][t] += inter[j] * v[r][j];
        }}
        bn += 128;
    }}
    for (int r = 0; r < R; r++)
        for (int t = 0; t < TM_; t++)
            for (ushort s = 16; s >= 1; s >>= 1) acc[r][t] += simd_shuffle_down(acc[r][t], s);
    if (lane == 0)
        for (int r = 0; r < R; r++)
            for (int t = 0; t < TM_; t++)
                out[r * n_out + out_row + t] = static_cast<bfloat16_t>(acc[r][t]{add});
    """


def _rule(shape: tuple, dtype: Any, quant: Any, device: frozenset, **extra: Any) -> str | None:
    n, k = shape
    if k % 128:
        return "k-tile"
    if n % TM or n < TM:
        return "n-tile"
    if k >= 16 * n:  # MLX (matmul.cpp gemv_axbpy) takes bn=8 once K >= 16 * N (eight simdgroups split K: another summation order)
        return "k-split"
    return None


select.register("lockstep.rows_matmul", "rows", _rule)


def supported(n: int, k: int) -> bool:
    return select.accepts("lockstep.rows_matmul", "rows", (n, k), None, None)


def rows_matmul(w: mx.array, x: mx.array, bias: mx.array | None = None) -> mx.array:
    """``x [R, K] @ w [N, K].T (+ bias)`` -> [R, N] bf16; row i has the bits of the one-row stock matmul (``addmm`` with a bias: the bias
    joins the float accumulator before the one rounding) of x[i]."""
    r, k = x.shape
    n = int(w.shape[0])
    key = (r, n, k, bias is not None)
    kern: Any = _KERNELS.get(key)
    if kern is None:
        kern = _KERNELS[key] = mx.fast.metal_kernel(
            name=f"rows_matmul_r{r}_n{n}_k{k}{'_b' if bias is not None else ''}",
            input_names=["w", "x", "b"] if bias is not None else ["w", "x"],
            output_names=["out"],
            source=kernel_source(r, bias is not None),
            header=f"constant int N_ = {n}; constant int K_ = {k};",
        )
    tgs = -(-n // (BM * TM))
    (out,) = kern(
        inputs=[w, x, bias] if bias is not None else [w, x],
        grid=(tgs * 32 * BM, 1, 1),
        threadgroup=(32 * BM, 1, 1),
        output_shapes=[(r, n)],
        output_dtypes=[mx.bfloat16],
    )
    return out  # type: ignore[no-any-return]


def is_quantized(module: Any) -> bool:
    import mlx.nn as nn

    return isinstance(module, nn.QuantizedLinear)


def quantized_eligible(module: Any, x: mx.array) -> bool:
    """A quantized linear of one bf16 position that the row-exact qmv kernel takes (affine bits 2/3/4/5/6/8, group 32/64/128;
    mxfp4/mxfp8 group 32; 2/3-bit and the fp modes on the qmv_fast layout only; K 64/128 on the quad tile, 4/8-bit).

    Anything else (nvfp4, non-fast 2/3-bit or fp layouts, K 64/128 off 4/8-bit) is declined and counted as ``row_lockstep_quantized_layout`` (a fallback
    the ``/monitoring/kernel-fallbacks`` route shows): it runs the stock one-row call inside its own row, so it never shares."""
    if not (is_quantized(module) and x.dtype == mx.bfloat16 and x.size == x.shape[-1]):
        return False
    from ..blocks import linear as shared_linear

    if shared_linear.get_quantized_supported()(module, x):
        return True
    STATS["q_declined"] += 1
    from yunshu_engine import fallbacks

    fallbacks.record(
        "row_lockstep_quantized_layout",
        lambda: (
            f"bits={getattr(module, 'bits', None)} group={getattr(module, 'group_size', None)} "
            f"mode={getattr(module, 'mode', 'affine')} K={x.shape[-1]}: no row-exact multi-row kernel, one stock call per row"
        ),
    )
    return False


def _quantized_rows(module: Any, xs: mx.array) -> mx.array:
    from ..blocks import linear as shared_linear

    return shared_linear.get_quantized_linear()(module, xs)  # type: ignore[no-any-return]


def switch_eligible(module: Any, x: mx.array, indices: mx.array) -> bool:
    """A routed-expert ``QuantizedSwitchLinear`` call of one decode position (indices [1, 1, k], x [1, 1, (k,) 1, K] bf16, unsorted,
    biasless): the unsorted ``gather_qmm`` over R such rows is bit-equal to the R one-row calls (moe_gather_rows_probe)."""
    return bool(
        x.dtype == mx.bfloat16
        and indices.ndim == 3
        and indices.shape[0] == 1
        and indices.shape[1] == 1
        and x.ndim == 5
        and x.shape[0] == 1
        and x.shape[1] == 1
        and x.shape[3] == 1
        and "bias" not in module
        and module.get("biases") is not None
        and getattr(module, "mode", "affine") == "affine"
    )


def _switch_gather(module: Any, x: mx.array, indices: mx.array) -> mx.array:
    return mx.gather_qmm(  # type: ignore[no-any-return]
        x,
        module["weight"],
        module["scales"],
        module.get("biases"),
        rhs_indices=indices,
        transpose=True,
        group_size=module.group_size,
        bits=module.bits,
        mode=module.mode,
        sorted_indices=False,
    )


def bias_ok(module: Any, n: int) -> bool:
    """No bias, or a bf16 vector of the N outputs (joined to the float accumulator before the one rounding, as ``addmm`` does)."""
    if "bias" not in module:
        return True
    bias = module["bias"]
    return bool(bias.dtype == mx.bfloat16 and bias.shape == (n,))


def eligible(module: Any, weight: Any, x: mx.array) -> bool:
    """A bf16 dense projection (bias-free or with a bf16 bias) of exactly one position that the row GEMV reads."""
    if x.dtype != mx.bfloat16 or weight.dtype != mx.bfloat16 or weight.ndim != 2:
        return False
    k = int(weight.shape[1])
    return (
        x.size == k
        and x.shape[-1] == k
        and supported(int(weight.shape[0]), k)
        and bias_ok(module, int(weight.shape[0]))
    )


def _one_row(module: Any, x: mx.array) -> mx.array:
    """The stock one-row call of a parked float projection (``nn.Linear.__call__`` without re-entering the lockstep patch)."""
    x2 = x.reshape(1, -1)
    if "bias" in module:
        return mx.addmm(module["bias"], x2, module.weight.T)
    return x2 @ module.weight.T


class _ModuleCall:
    """A parked call of a whole module (``moe_rows``): its argument structure and array leaves."""

    __slots__ = ("spec", "leaves")

    def __init__(self, spec: Any, leaves: list[Any]) -> None:
        self.spec = spec
        self.leaves = leaves


class _Lockstep:
    def __init__(
        self,
        fns: list[Callable[[], Any]],
        swap: Callable[[int, bool], None] | None = None,
    ) -> None:
        self.swap = swap
        self.main = greenlet.getcurrent()
        self.results: list[Any] = [None] * len(fns)
        self.glets = []
        for i, fn in enumerate(fns):
            g = greenlet.greenlet(self._body(i, fn))
            g.gr_context = contextvars.copy_context()
            self.glets.append(g)
        self.owners = {id(g) for g in self.glets}
        self.parked: dict[
            int, tuple[int, Any, mx.array]
        ] = {}  # row -> (weight id, module, x)

    def _body(self, i: int, fn: Callable[[], Any]) -> Callable[..., None]:
        def run(*_first: Any) -> None:
            self.results[i] = fn()

        return run

    def owns(self) -> bool:
        return id(greenlet.getcurrent()) in self.owners

    def park(self, module: Any, weight: Any, x: Any) -> mx.array:
        return self.main.switch((id(weight), module, x))  # type: ignore[no-any-return]

    def park_key(self, key: Any, module: Any, payload: Any) -> Any:
        return self.main.switch((key, module, payload))

    def _advance(self, k: int, payload: Any = None) -> None:
        if self.swap is not None:
            self.swap(k, True)  # the row's own model state is in place while it runs
        try:
            got = self.glets[k].switch(payload)
        finally:
            if self.swap is not None:
                self.swap(k, False)
        if not self.glets[k].dead:
            self.parked[k] = got

    def _switch_part(self, w: Any, part: list[int]) -> mx.array:
        if len(part) == 1:
            x, idx = self.parked[part[0]][2]
            STATS["switch_stock_calls"] += 1
            return _switch_gather(w, x, idx)
        xs = mx.concatenate([self.parked[k][2][0] for k in part], axis=0)
        idx = mx.concatenate([self.parked[k][2][1] for k in part], axis=0)
        if not STATS["switch_shared_calls"]:
            logger.info(
                "row lockstep engaged: %d rows share one routed-expert gather",
                len(part),
            )
        STATS["switch_shared_calls"] += 1
        STATS["switch_rows_shared"] += len(part)
        if STATS["switch_shared_calls"] % LOG_EVERY == 1:
            logger.info("row lockstep counters: %s", STATS)
        return _switch_gather(w, xs, idx)

    def run(self) -> list[Any]:
        try:
            for k in range(len(self.glets)):
                self._advance(k)
            while self.parked:
                first = min(self.parked)
                key = self.parked[first][0]
                group = sorted(k for k, (kk, _, _) in self.parked.items() if kk == key)
                w = self.parked[first][1]
                if isinstance(self.parked[first][2], _ModuleCall):
                    from . import moe_rows

                    cap = moe_rows.row_cap(w)
                    for lo in range(0, len(group), cap):
                        part = group[lo : lo + cap]
                        calls = [
                            (self.parked[k][2].spec, self.parked[k][2].leaves)
                            for k in part
                        ]
                        ys = moe_rows.run_part(w, calls)
                        for j, k in enumerate(part):
                            self.parked.pop(k)
                            self._advance(k, ys[j])
                    continue
                for lo in range(0, len(group), MAX_ROWS):
                    part = group[lo : lo + MAX_ROWS]
                    if isinstance(self.parked[part[0]][2], tuple):
                        ys = self._switch_part(w, part)
                        for j, k in enumerate(part):
                            self.parked.pop(k)
                            self._advance(k, ys[j : j + 1])
                        continue
                    if len(part) == 1:
                        x = self.parked[part[0]][2]
                        y = w(x) if is_quantized(w) else _one_row(w, x)
                        STATS["stock_calls"] += 1
                    else:
                        xs = mx.concatenate(
                            [self.parked[k][2].reshape(1, -1) for k in part], axis=0
                        )
                        y = (
                            _quantized_rows(w, xs)
                            if is_quantized(w)
                            else rows_matmul(w.weight, xs, w.get("bias"))
                        )
                        quant = is_quantized(w)
                        _engaged()[0] += 1
                        if not STATS["shared_calls"]:
                            logger.info(
                                "row lockstep engaged: %d rows share a projection",
                                len(part),
                            )
                        STATS["shared_calls"] += 1
                        STATS["rows_shared"] += len(part)
                        if quant:
                            STATS["q_shared_calls"] += 1
                            STATS["q_rows_shared"] += len(part)
                        if STATS["shared_calls"] % LOG_EVERY == 1:
                            logger.info("row lockstep counters: %s", STATS)
                    for j, k in enumerate(part):
                        x = self.parked.pop(k)[2]
                        self._advance(k, y[j : j + 1].reshape(*x.shape[:-1], -1))
        finally:
            for g in self.glets:
                if not g.dead:
                    g.throw()
        return self.results


def run_rows(
    fns: list[Callable[[], Any]], swap: Callable[[int, bool], None] | None = None
) -> list[Any]:
    """Run the row callables in lockstep (their eligible projections shared); a single row or a nested call just runs.

    ``swap(k, True)`` runs before every switch into row ``k`` and ``swap(k, False)`` after it parks or ends: a model
    that keeps per-row state on itself (mRoPE offsets) has the row's own state in place whenever that row runs."""
    global _RUN
    if len(fns) < 2 or _RUN is not None or greenlet is None:
        return [fn() for fn in fns]
    run = _RUN = _Lockstep(fns, swap)
    try:
        return run.run()
    finally:
        _RUN = None


def intercept(module: Any, weight: Any, x: mx.array) -> mx.array | None:
    """Called by the patched projection calls: park at the shared GEMV when inside a lockstep row, else None (stock)."""
    run = _RUN
    if (
        run is None
        or not run.owns()
        or not (quantized_eligible(module, x) or eligible(module, weight, x))
    ):
        return None
    return run.park(module, weight, x)


def intercept_switch(
    module: Any, x: mx.array, indices: mx.array, sorted_indices: bool
) -> mx.array | None:
    """Called by the patched ``QuantizedSwitchLinear``: park at the shared routed-expert gather inside a lockstep row, else None."""
    run = _RUN
    if (
        run is None
        or sorted_indices
        or not run.owns()
        or not switch_eligible(module, x, indices)
    ):
        return None
    return run.park(module, module["weight"], (x, indices))


def intercept_module(module: Any, args: tuple, kwargs: dict) -> Any:
    """Called by a parking sparse-MoE module (``moe_rows``): park at the module inside a lockstep row and return the
    result of the one stacked call, else ``NOT_PARKED`` (the caller runs its own stock call)."""
    run = _RUN
    if run is None or not run.owns():
        return NOT_PARKED
    from . import moe_rows

    sig = moe_rows.call_signature(args, kwargs)
    if isinstance(sig, str):
        moe_rows.decline(sig)
        return NOT_PARKED
    if moe_rows.row_cap(module) < 2:
        moe_rows.decline("no_top_k")
        return NOT_PARKED
    spec, leaves = sig
    return run.park_key(("module", id(module), spec), module, _ModuleCall(spec, leaves))
