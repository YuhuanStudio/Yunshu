# Patches upstream mlx symbols (see vendor.json kind=patches; `just vendor-check` flags source changes)
"""Row-invariant projections and attention for short decode windows on the generic layer.

A speculative window (2..8 positions, one upstream call) must give each position the bits of the one-token
decode call. Stock MLX picks a different kernel with the row count: ``quantized_matmul`` (qmv at one row,
qmm above), ``x @ W.T`` (GEMV, GEMM), and the SDPA kernel with one query row versus T (probe 11-16, M3,
teacher forced: Gemma-4 E2B 0/48 and Qwen2.5-7B 0/48 positions bitwise equal; per op only the projections,
the tied head and, on Gemma-4, a few SDPA calls differ, RMSNorm never).

Inside ``window()`` (the generic layer's decode window with more than one position), calls of marked
language-model layers take the one-token arithmetic per row:
- ``QuantizedLinear`` / ``QuantizedEmbedding.as_linear``: ``row_exact_qmv`` (each row equals the one-row
  ``quantized_matmul``; weights are read once for the window); layouts it cannot take run one stock one-row
  call per row (counted).
- ``Linear`` / ``Embedding.as_linear`` (unquantized): one stock one-row call per row (counted).
- ``mx.fast.scaled_dot_product_attention`` with T query rows: one call per query position over the keys that
  position sees (the T=1 call, mask sliced to the row), so the SDPA kernel plan is the decode one.
- ``RotatingKVCache`` (a sliding window) whose window reaches past its size: the T rows are written one token
  at a time, exactly as T decodes would (the stock T>1 update re-orders the buffer temporally; one-token decode
  rotates it, and attention sums the keys in buffer order, so the order is part of the bits). The cache is left as
  T decodes leave it; the call returns the stock result (so any attention that is not row-aware stays correct) and
  the SDPA patch gives row i the buffer as it stood after its own write. A partly accepted window is replayed the same way
  (``replay()``), so the cache a window leaves is the cache plain decode would have.
Outside ``window()`` or on one row nothing changes (decode and prefill keep the stock calls).
"""

from __future__ import annotations

import contextlib
import importlib
from collections.abc import Callable, Iterator
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from . import install_registry, row_lockstep

# Rows (window positions) per call that take the one-token-arithmetic path. Source: the row-exact qmv contract
# (tests/unit/fixtures/quantized_row_kernels_contract.json, probe3) freezes row_exact == stock one-row at
# rows 1, 2, 4, 7, 8, 16; the same bound as kernels.batch_invariant.MAX_ROWS and row_lockstep.MAX_ROWS (the widest speculative
# window the engine builds). Larger calls use the stock batched path.
MAX_ROWS = 8
_STATE: dict[str, Any] = {"installed": False, "depth": 0, "replay": 0, "rows": {}}
_MARK = "_yunshu_window_rows"


def get_quantized_linear() -> Callable[[Any, mx.array], mx.array]:
    """The registered row-exact quantized projection (the one ``blocks.linear`` holds); imported late: blocks import kernels."""
    from ..blocks.linear import get_quantized_linear as registered

    return registered()


@contextlib.contextmanager
def window() -> Iterator[None]:
    """Scope of one decode-window upstream call (single MLX thread)."""
    _STATE["depth"] += 1
    try:
        yield
    finally:
        _STATE["depth"] -= 1
        if not _STATE["depth"]:
            _STATE["rows"].clear()


@contextlib.contextmanager
def replay() -> Iterator[None]:
    """Scope of a cache transaction's commit: the kept window rows are replayed one token at a time."""
    _STATE["replay"] += 1
    try:
        yield
    finally:
        _STATE["replay"] -= 1


def window_if(rows: int) -> contextlib.AbstractContextManager[None]:
    """``window()`` for a call of more than one position, else a no-op scope."""
    return window() if rows > 1 else contextlib.nullcontext()


def mark(language_model: Any) -> int:
    """Flag every projection and embedding head of ``language_model``; return how many."""
    n = 0
    for _, module in getattr(language_model, "named_modules", lambda: [])():
        if isinstance(
            module, (nn.Linear, nn.QuantizedLinear, nn.Embedding, nn.QuantizedEmbedding)
        ):
            setattr(module, _MARK, True)
            n += 1
    return n


def _rows(x: mx.array) -> int:
    return int(x.size // x.shape[-1]) if x.ndim and x.shape[-1] else 0


def _note(kind: str, module: Any, x: mx.array) -> None:
    from .. import fallbacks

    fallbacks.record(
        f"window_rows_{kind}",
        lambda: (
            f"{type(module).__name__} rows={_rows(x)} K={x.shape[-1]}: one launch per row"
        ),
    )


def _per_row(one_row: Any, x: mx.array) -> mx.array:
    rows = _rows(x)
    flat = x.reshape(rows, x.shape[-1])
    y = mx.concatenate([one_row(flat[r : r + 1][None])[0] for r in range(rows)], axis=0)
    return y.reshape(*x.shape[:-1], -1)


class _HeadView:
    """A QuantizedEmbedding seen as a quantized linear (the tied head), for the row-exact planner."""

    def __init__(self, embedding: Any, stock: Any):
        self.embedding = embedding
        self.weight, self.scales, self.biases = (
            embedding.weight,
            embedding.scales,
            embedding.biases,
        )
        self.bits, self.group_size = embedding.bits, embedding.group_size
        self.mode = getattr(embedding, "mode", "affine")
        self._stock = stock

    def __call__(self, x: mx.array) -> mx.array:
        return self._stock(self.embedding, x)  # type: ignore[no-any-return]

    def __contains__(self, key: str) -> bool:
        return False


def _head_view(embedding: Any, stock: Any) -> _HeadView:
    view = embedding.__dict__.get("_yunshu_head_view")
    if view is None or view.weight is not embedding.weight:
        view = _HeadView(embedding, stock)
        object.__setattr__(embedding, "_yunshu_head_view", view)
    return view  # type: ignore[no-any-return]


def _slice_mask(mask: Any, i: int, t: int, s: int, s_i: int) -> Any:
    """Row ``i`` of a [..., T, S] mask over the first ``s_i`` keys (broadcast axes are kept)."""
    if mask is None or isinstance(mask, str):
        return None
    if mask.shape[-2] == t:
        mask = mask[..., i : i + 1, :]
    if mask.shape[-1] == s:
        mask = mask[..., :s_i]
    return mask


def install() -> bool:
    """Patch the layer calls once (chained over whatever is installed); False when already patched."""
    if _STATE["installed"]:
        return True
    from mlx.nn.layers.quantized import QuantizedEmbedding, QuantizedLinear

    from ..blocks import (
        linear as route_table,
    )  # once, not per call: the router is read off the module at call time

    def routed(module: Any, x: mx.array, head: bool) -> bool:
        return (
            route_table.window_route(
                _rows(x),
                depth=_STATE["depth"],
                marked=bool(getattr(module, _MARK, False)),
                head=head,
                max_rows=MAX_ROWS,
            )
            is not None
        )

    stock_qlinear = QuantizedLinear.__call__
    stock_linear = nn.Linear.__call__
    stock_qhead = QuantizedEmbedding.as_linear
    stock_head = nn.Embedding.as_linear
    stock_sdpa = mx.fast.scaled_dot_product_attention
    from mlx_vlm.models.cache import RotatingKVCache

    stock_rotating = RotatingKVCache.update_and_fetch

    def rotating_update(self: Any, keys: mx.array, values: mx.array) -> Any:
        s_new = keys.shape[2]
        if (
            (_STATE["depth"] or _STATE["replay"])
            and 1 < s_new <= MAX_ROWS
            and self.keys is not None
            and self.offset + s_new > self.max_size
        ):
            names = ("keys", "values", "offset", "_idx")
            before = {n: getattr(self, n) for n in names}
            # what attention that is not row-aware reads: the stock multi-token result (temporal order, T-row mask)
            k_all, v_all = stock_rotating(self, keys, values)
            k_all, v_all = mx.array(k_all), mx.array(v_all)
            for n in names:
                setattr(self, n, before[n])
            ks, vs = [], []
            for i in range(s_new):
                k_i, v_i = stock_rotating(
                    self, keys[:, :, i : i + 1], values[:, :, i : i + 1]
                )
                # the buffer is written in place: keep the value row i read, not the object later rows overwrite
                ks.append(mx.array(k_i))
                vs.append(mx.array(v_i))
            if _STATE["depth"]:
                _STATE["rows"][id(k_all)] = (
                    ks,
                    vs,
                    k_all,
                )  # the cache is left as T decodes leave it
            return k_all, v_all
        return stock_rotating(self, keys, values)

    def qlinear_call(self: Any, x: mx.array) -> mx.array:
        shared = row_lockstep.intercept(self, self.weight, x)
        if shared is not None:
            return shared
        if routed(self, x, False):
            return get_quantized_linear()(self, x)
        return stock_qlinear(self, x)  # type: ignore[no-any-return]

    def linear_call(self: Any, x: mx.array) -> mx.array:
        shared = row_lockstep.intercept(self, self.weight, x)
        if shared is not None:
            return shared
        if routed(self, x, False):
            _note("dense", self, x)
            return _per_row(lambda r: stock_linear(self, r), x)
        return stock_linear(self, x)  # type: ignore[no-any-return]

    def qhead_as_linear(self: Any, x: mx.array) -> mx.array:
        if routed(self, x, True):
            return get_quantized_linear()(_head_view(self, stock_qhead), x)  # type: ignore[arg-type]
        return stock_qhead(self, x)  # type: ignore[no-any-return]

    def head_as_linear(self: Any, x: mx.array) -> mx.array:
        shared = row_lockstep.intercept(self, self.weight, x)
        if shared is not None:
            return shared
        if routed(self, x, True):
            _note("dense", self, x)
            return _per_row(lambda r: stock_head(self, r), x)
        return stock_head(self, x)  # type: ignore[no-any-return]

    def sdpa(
        q: mx.array, k: mx.array, v: mx.array, *args: Any, **kwargs: Any
    ) -> mx.array:
        t = q.shape[2] if q.ndim == 4 else 1
        if not _STATE["depth"] or not 1 < t <= MAX_ROWS:
            return stock_sdpa(q, k, v, *args, **kwargs)  # type: ignore[no-any-return]
        mask = kwargs.pop("mask", None)
        rows = _STATE["rows"].get(id(k))
        if rows is not None and rows[2] is k and len(rows[0]) == t:
            # a wrapped sliding window: row i reads the buffer as one-token decode i left it (the decode mask is none)
            ks, vs, _ = rows
            outs = [
                stock_sdpa(q[:, :, i : i + 1], ks[i], vs[i], *args, mask=None, **kwargs)
                for i in range(t)
            ]
            return mx.concatenate(outs, axis=2)
        s = k.shape[2]
        # a causal window: position i sees the keys up to itself; a maskless call is not causal, keep all keys
        trim = mask is not None
        outs = []
        for i in range(t):
            s_i = s - (t - 1 - i) if trim else s
            outs.append(
                stock_sdpa(
                    q[:, :, i : i + 1],
                    k[:, :, :s_i],
                    v[:, :, :s_i],
                    *args,
                    mask=_slice_mask(mask, i, t, s, s_i),
                    **kwargs,
                )
            )
        return mx.concatenate(outs, axis=2)

    switch_stock: list[tuple[type, Any]] = []

    def patch_switch(cls: type) -> None:
        stock = cls.__call__

        def switch_call(
            self: Any, x: mx.array, indices: mx.array, sorted_indices: bool = False
        ) -> mx.array:
            shared = row_lockstep.intercept_switch(self, x, indices, sorted_indices)
            if shared is not None:
                return shared
            return stock(self, x, indices, sorted_indices)  # type: ignore[no-any-return]

        switch_stock.append((cls, stock))
        cls.__call__ = switch_call  # type: ignore[method-assign]

    for mod in ("mlx_vlm.models.switch_layers", "mlx_lm.models.switch_layers"):
        with contextlib.suppress(ImportError):  # one of the two packages may be absent
            patch_switch(importlib.import_module(mod).QuantizedSwitchLinear)
    _STATE["switch_stock"] = switch_stock
    RotatingKVCache.update_and_fetch = rotating_update  # type: ignore[method-assign]
    QuantizedLinear.__call__ = qlinear_call  # type: ignore[method-assign]
    nn.Linear.__call__ = linear_call  # type: ignore[method-assign]
    QuantizedEmbedding.as_linear = qhead_as_linear  # type: ignore[method-assign]
    nn.Embedding.as_linear = head_as_linear  # type: ignore[method-assign]
    mx.fast.scaled_dot_product_attention = sdpa
    _STATE["installed"] = True
    install_registry.touched("kernels.window_rows")
    _STATE["stock"] = (
        stock_qlinear,
        stock_linear,
        stock_qhead,
        stock_head,
        stock_sdpa,
        stock_rotating,
    )
    return True


def uninstall() -> None:
    """Restore the calls installed over (tests)."""
    if not _STATE["installed"]:
        return
    from mlx.nn.layers.quantized import QuantizedEmbedding, QuantizedLinear

    qlinear, linear, qhead, head, sdpa, rotating = _STATE.pop("stock")
    from mlx_vlm.models.cache import RotatingKVCache

    for cls, stock in _STATE.pop("switch_stock", []):
        cls.__call__ = stock  # type: ignore[method-assign]
    RotatingKVCache.update_and_fetch = rotating  # type: ignore[method-assign]
    QuantizedLinear.__call__ = qlinear  # type: ignore[method-assign]
    nn.Linear.__call__ = linear  # type: ignore[method-assign]
    QuantizedEmbedding.as_linear = qhead  # type: ignore[method-assign]
    nn.Embedding.as_linear = head  # type: ignore[method-assign]
    mx.fast.scaled_dot_product_attention = sdpa
    _STATE["installed"] = False


install_registry.register(
    "kernels.window_rows", uninstall, active=lambda: bool(_STATE["installed"])
)
