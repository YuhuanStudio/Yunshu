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
from typing import Any, cast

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
    "window_positions": 0,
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


def _rule(
    shape: tuple, dtype: Any, quant: Any, device: frozenset, **extra: Any
) -> str | None:
    n, k = shape
    if k % 128:
        return "k-tile"
    if n % TM or n < TM:
        return "n-tile"
    # MLX (matmul.cpp gemv_axbpy) takes bn=8 once K >= 16 * N (eight simdgroups split K: another summation order)
    if k >= 16 * n:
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
    """A quantized linear of bf16 positions (one, or a decode window's) that the row-exact qmv kernel takes (affine bits 2/3/4/5/6/8, group 32/64/128;
    mxfp4/mxfp8 group 32; 2/3-bit and the fp modes on the qmv_fast layout only; K 64/128 on the quad tile, 4/8-bit).

    Anything else (nvfp4, non-fast 2/3-bit or fp layouts, K 64/128 off 4/8-bit) is declined and counted as ``row_lockstep_quantized_layout`` (a fallback
    the ``/monitoring/kernel-fallbacks`` route shows): it runs the stock one-row call inside its own row, so it never shares."""
    if not (is_quantized(module) and x.dtype == mx.bfloat16):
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
    """A bf16 dense projection (bias-free or with a bf16 bias) of one or a window's few positions that the row GEMV reads."""
    if x.dtype != mx.bfloat16 or weight.dtype != mx.bfloat16 or weight.ndim != 2:
        return False
    k = int(weight.shape[1])
    return (
        x.shape[-1] == k
        and supported(int(weight.shape[0]), k)
        and bias_ok(module, int(weight.shape[0]))
    )


def _one_row(module: Any, x: mx.array) -> mx.array:
    """The stock one-row call of a parked float projection (``nn.Linear.__call__`` without re-entering the lockstep patch)."""
    x2 = x.reshape(1, -1)
    if "bias" in module:
        return mx.addmm(module["bias"], x2, module.weight.T)
    return cast(mx.array, x2 @ module.weight.T)


class _ModuleCall:
    """A parked call of a whole module (``moe_rows``): its argument structure and array leaves."""

    __slots__ = ("spec", "leaves")

    def __init__(self, spec: Any, leaves: list[Any]) -> None:
        self.spec = spec
        self.leaves = leaves


class _LayerCall(_ModuleCall):
    """A parked call of a whole decoder layer (``layer_rows``): the stacked arguments plus the per-row ones (cache, mask ...)."""

    __slots__ = ("rowargs",)

    def __init__(self, spec: Any, leaves: list[Any], rowargs: dict) -> None:
        super().__init__(spec, leaves)
        self.rowargs = rowargs


_STACK = {"rows": 0}  # rows of the stacked decoder-layer call being run (0: none)


class stack_rows:
    """Scope of one stacked decoder-layer call: its projections over exactly that many positions are one shared GEMV, run at once."""

    def __init__(self, rows: int) -> None:
        self.rows = rows

    def __enter__(self) -> None:
        _STACK["rows"] = self.rows

    def __exit__(self, *exc: Any) -> None:
        _STACK["rows"] = 0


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
            int, tuple[int, Any, Any, int]
        ] = {}  # row -> (weight id, module, payload, positions)

    def _body(self, i: int, fn: Callable[[], Any]) -> Callable[..., None]:
        def run(*_first: Any) -> None:
            self.results[i] = fn()

        return run

    def owns(self) -> bool:
        return id(greenlet.getcurrent()) in self.owners

    def park(self, module: Any, weight: Any, x: Any, n: int) -> mx.array:
        # n: the positions of x, counted once here
        return cast(mx.array, self.main.switch((id(weight), module, x, n)))

    def park_key(self, key: Any, module: Any, payload: Any) -> Any:
        return self.main.switch((key, module, payload, 0))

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

    def _position_parts(self, group: list[int]) -> list[list[int]]:
        """Split the rows parked at one projection into calls of at most MAX_ROWS positions in all (a window row brings its own
        positions; every position keeps the bits of its one-row call whatever shares the call)."""
        parts: list[list[int]] = []
        total = 0
        for k in group:
            n = self.parked[k][3]
            if not parts or total + n > MAX_ROWS:
                parts.append([])
                total = 0
            parts[-1].append(k)
            total += n
        return parts

    def run(self) -> list[Any]:
        try:
            for k in range(len(self.glets)):
                self._advance(k)
            while self.parked:
                first = min(self.parked)
                key = self.parked[first][0]
                group = sorted(k for k, (kk, *_) in self.parked.items() if kk == key)
                w = self.parked[first][1]
                if isinstance(self.parked[first][2], _LayerCall):
                    from . import layer_rows

                    cap = layer_rows.row_cap(w)
                    for lo in range(0, len(group), cap):
                        part = group[lo : lo + cap]
                        ys = layer_rows.run_part(
                            w,
                            [
                                (c.spec, c.leaves, c.rowargs)
                                for c in (self.parked[k][2] for k in part)
                            ],
                        )
                        for j, k in enumerate(part):
                            self.parked.pop(k)
                            self._advance(k, ys[j])
                    continue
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
                if isinstance(self.parked[group[0]][2], tuple):
                    for lo in range(0, len(group), MAX_ROWS):
                        part = group[lo : lo + MAX_ROWS]
                        part_out = self._switch_part(w, part)
                        for j, k in enumerate(part):
                            self.parked.pop(k)
                            self._advance(k, part_out[j : j + 1])
                    continue
                for part in self._position_parts(group):
                    sizes = [self.parked[k][3] for k in part]
                    total = sum(sizes)
                    quant = is_quantized(w)
                    if total == 1:
                        x = self.parked[part[0]][2]
                        y = w(x) if quant else _one_row(w, x)
                        STATS["stock_calls"] += 1
                    else:
                        xs = mx.concatenate(
                            [
                                self.parked[k][2].reshape(
                                    -1, self.parked[k][2].shape[-1]
                                )
                                for k in part
                            ],
                            axis=0,
                        )
                        y = (
                            _quantized_rows(w, xs)
                            if quant
                            else rows_matmul(w.weight, xs, w.get("bias"))
                        )
                        if len(part) > 1:
                            _engaged()[0] += 1
                        if not STATS["shared_calls"]:
                            logger.info(
                                "row lockstep engaged: %d rows share a projection",
                                len(part),
                            )
                        if len(part) > 1:
                            STATS["shared_calls"] += 1
                            STATS["rows_shared"] += len(part)
                        if total > len(part):
                            STATS["window_positions"] += total - len(part)
                        if quant and len(part) > 1:
                            STATS["q_shared_calls"] += 1
                            STATS["q_rows_shared"] += len(part)
                        if STATS["shared_calls"] % LOG_EVERY == 1:
                            logger.info("row lockstep counters: %s", STATS)
                    at = 0
                    for k, m in zip(part, sizes, strict=True):
                        x = self.parked.pop(k)[2]
                        self._advance(k, y[at : at + m].reshape(*x.shape[:-1], -1))
                        at += m
        finally:
            for g in self.glets:
                if not g.dead:
                    try:
                        g.throw()
                    except Exception:  # noqa: BLE001 - every row must unwind now, inside this step
                        logger.warning(
                            "row lockstep: a row failed while unwinding", exc_info=True
                        )
        return self.results


def run_rows(
    fns: list[Callable[[], Any]], swap: Callable[[int, bool], None] | None = None
) -> list[Any]:
    """Run the row callables in lockstep (their eligible projections shared); a single row or a nested call just runs.

    ``swap(k, True)`` runs before every switch into row ``k`` and ``swap(k, False)`` after it parks or ends: a model
    that keeps per-row state on itself (mRoPE offsets) has the row's own state in place whenever that row runs."""
    global _RUN
    if len(fns) < 2 or _RUN is not None or greenlet is None:
        out = []
        # one after another, each with its own state in place
        for k, fn in enumerate(fns):
            if swap is not None:
                swap(k, True)
            try:
                out.append(fn())
            finally:
                if swap is not None:
                    swap(k, False)
        return out
    run = _RUN = _Lockstep(fns, swap)
    try:
        return run.run()
    finally:
        _RUN = None


def positions_of(x: mx.array) -> int:
    """Positions of a projection input ``[..., K]`` (the product of the leading dims), 0 when the leading dims are batched
    (more than one non-trivial dim is not a decode row's input)."""
    shape = x.shape
    nd = len(shape)
    # the shapes a decode row's input has ([K], [n, K], [1, n, K], [n, 1, K]) without building a list per projection call
    if nd == 2:
        return int(shape[0])
    if nd == 1:
        return 1
    if nd == 3:
        a, b = int(shape[0]), int(shape[1])
        if a == 1:
            return b
        return a if b == 1 else 0
    lead = [int(d) for d in shape[:-1]]
    if sum(1 for d in lead if d != 1) > 1:
        return 0
    n = 1
    for d in lead:
        n *= d
    return n


def intercept(
    module: Any, weight: Any, x: mx.array, window: bool | Callable[[], bool] = False
) -> mx.array | None:
    """Called by the patched projection calls: park at the shared GEMV when inside a lockstep row, else None (stock).

    One position always shares; a window of 2..MAX_ROWS positions only when ``window`` says the window route would take the call
    (the call the serial row runs with one-row arithmetic per position: ``window_rows`` ``routed``)."""
    run = _RUN
    if _STACK["rows"]:
        return _stacked_projection(module, x)
    if run is None or not run.owns():
        return None
    n = positions_of(x)
    if n < 1:
        return None
    if n > 1 and not (n <= MAX_ROWS and (window() if callable(window) else window)):
        # the window route is asked only for a window: a decode row's one position never needs it
        return None
    if not (quantized_eligible(module, x) or eligible(module, weight, x)):
        return None
    return run.park(module, weight, x, n)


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
    return run.park(module, module["weight"], (x, indices), 0)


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


def intercept_layer(module: Any, args: tuple, kwargs: dict) -> Any:
    """Called by a parking decoder layer (``layer_rows``): park at the layer inside a lockstep row and return the row's result of the
    one stacked call, else ``NOT_PARKED`` (the caller runs its own stock call)."""
    run = _RUN
    if run is None or not run.owns():
        return NOT_PARKED
    from . import layer_rows

    if layer_rows.is_suspended():
        layer_rows._decline("row_adapters")
        return NOT_PARKED
    sig = layer_rows.call_signature(module, args, kwargs)
    if isinstance(sig, str):
        return NOT_PARKED
    spec, leaves, rowargs = sig
    return run.park_key(
        ("layer", id(module), spec), module, _LayerCall(spec, leaves, rowargs)
    )


def _stacked_projection(module: Any, x: mx.array) -> mx.array | None:
    """A projection inside a stacked decoder-layer call: the R rows' positions go through one shared GEMV now (None: not eligible)."""
    rows = _STACK["rows"]
    if positions_of(x) != rows or rows > MAX_ROWS:
        return None
    if is_quantized(module):
        if not quantized_eligible(module, x):
            return None
        y = _quantized_rows(module, x.reshape(rows, x.shape[-1]))
    else:
        weight = module.weight
        if not eligible(module, weight, x):
            return None
        y = rows_matmul(weight, x.reshape(rows, x.shape[-1]), module.get("bias"))
    return y.reshape(*x.shape[:-1], -1)  # type: ignore[no-any-return]
