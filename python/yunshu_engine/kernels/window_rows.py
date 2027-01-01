# Patches upstream mlx symbols (see vendor.json kind=patches; `just vendor-check` flags source changes)
"""Row-invariant projections and attention for short decode windows on the generic layer.

The projection call sites (``QuantizedLinear`` / ``Linear`` ``__call__``, the tied head's ``as_linear``, ``QuantizedSwitchLinear``) are owned per
instance: ``mark`` swaps each marked module of the language model to a subclass of its own class (``blocks.owned`` pattern, same ``__name__``) whose
call routes through ``blocks.linear.window_route`` and falls through to the class's own call. Only the SDPA function and ``RotatingKVCache``
(a module function and an upstream class with no per-instance seam) stay patches in ``install``.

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
import types
from collections.abc import Callable, Iterator
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from ..blocks.owned import ClassSwaps
from . import install_registry, row_lockstep
from .patching import PatchSet

# Rows (window positions) per call that take the one-token-arithmetic path. Source: the row-exact qmv contract
# (tests/unit/fixtures/quantized_row_kernels_contract.json, probe3) freezes row_exact == stock one-row at
# rows 1, 2, 4, 7, 8, 16; the same bound as row_lockstep.MAX_ROWS (the widest speculative
# window the engine builds). Larger calls use the stock batched path.
MAX_ROWS = 8
_PATCHES = (
    PatchSet()
    # every upstream attribute install() rebinds (sdpa, RotatingKVCache); uninstall() restores them
)
# the modules mark() swapped to an owning subclass; uninstall() puts their own class back
_SWAPS = ClassSwaps()
_RINGS: dict[type, type] = {}  # cache class -> the one class of its rings
_STATE: dict[str, Any] = {"installed": False, "depth": 0, "replay": 0, "rows": {}}
_MARK = "_yunshu_window_rows"
_HELPERS: dict[
    Any, Any
] = {}  # an upstream helper: its copy reading this module's ``mx``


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


def _routed(module: Any, x: mx.array, head: bool) -> bool:
    from ..blocks import (
        linear as route_table,  # the router is read off the module at call time
    )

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


class _QuantizedLinearRows:
    """A marked ``QuantizedLinear``: the lockstep park or the row-exact window projection, else the class's own call."""

    OWNED_BY = "kernels.window_rows"

    def __call__(self, x: mx.array) -> mx.array:
        weight = self.weight  # type: ignore[attr-defined]
        shared = row_lockstep.intercept(
            self, weight, x, lambda: _routed(self, x, False)
        )
        if shared is not None:
            return shared
        if _routed(self, x, False):
            return get_quantized_linear()(self, x)
        return super().__call__(x)  # type: ignore[misc, no-any-return]


class _LinearRows:
    """A marked ``Linear`` (unquantized): the lockstep park or the float window projection, else the class's own call."""

    OWNED_BY = "kernels.window_rows"

    def __call__(self, x: mx.array) -> mx.array:
        weight = self.weight  # type: ignore[attr-defined]
        shared = row_lockstep.intercept(
            self, weight, x, lambda: _routed(self, x, False)
        )
        if shared is not None:
            return shared
        if _routed(self, x, False):
            return _float_window(self, x, lambda r: nn.Linear.__call__(self, r))  # type: ignore[arg-type]
        return super().__call__(x)  # type: ignore[misc, no-any-return]


class _QuantizedEmbeddingRows:
    """A marked ``QuantizedEmbedding``: the tied head as a row-exact quantized projection in a window, else the class's own ``as_linear``."""

    OWNED_BY = "kernels.window_rows"

    def as_linear(self, x: mx.array) -> mx.array:
        if _routed(self, x, True):
            return get_quantized_linear()(
                _head_view(self, nn.QuantizedEmbedding.as_linear), x
            )  # type: ignore[arg-type]
        return super().as_linear(x)  # type: ignore[misc, no-any-return]


class _EmbeddingRows:
    """A marked ``Embedding`` (unquantized): the lockstep park or the float window head, else the class's own ``as_linear``."""

    OWNED_BY = "kernels.window_rows"

    def as_linear(self, x: mx.array) -> mx.array:
        weight = self.weight  # type: ignore[attr-defined]
        shared = row_lockstep.intercept(self, weight, x, lambda: _routed(self, x, True))
        if shared is not None:
            return shared
        if _routed(self, x, True):
            return _float_window(self, x, lambda r: nn.Embedding.as_linear(self, r))  # type: ignore[arg-type]
        return super().as_linear(x)  # type: ignore[misc, no-any-return]


class _SwitchRows:
    """A routed-expert ``QuantizedSwitchLinear``: the lockstep park at the shared gather, else the class's own call."""

    OWNED_BY = "kernels.window_rows"

    def __call__(
        self, x: mx.array, indices: mx.array, sorted_indices: bool = False
    ) -> mx.array:
        shared = row_lockstep.intercept_switch(self, x, indices, sorted_indices)
        if shared is not None:
            return shared
        return super().__call__(x, indices, sorted_indices)  # type: ignore[misc, no-any-return]


def _switch_bases() -> list[type]:
    """The ``QuantizedSwitchLinear`` classes of the packages the engine runs on (one of the two may be absent)."""
    out: list[type] = []
    for mod in ("mlx_vlm.models.switch_layers", "mlx_lm.models.switch_layers"):
        with contextlib.suppress(ImportError):
            out.append(importlib.import_module(mod).QuantizedSwitchLinear)
    return out


def _owned_by_window(mixin: type, own_class: type) -> type:
    """The subclass of ``own_class`` (the module's current class) with ``mixin`` in front; same ``__name__`` / ``__module__``, and the
    model's own class behind ``blocks.owned.base_class`` so every strict class gate keeps working."""
    from ..blocks.owned import owned_class

    return owned_class(own_class, mixin)


def _own_call(module: Any, base: type, mixin: type, attr: str) -> bool:
    """Swap ``module`` to the owning subclass when its class runs the base class's own ``attr`` (a subclass that overrides the call
    computes something else, as before: the class-level patch it never reached). Idempotent."""
    cls = type(module)
    if issubclass(cls, mixin) or getattr(cls, attr) is not getattr(base, attr):
        return False
    _SWAPS.swap(module, _owned_by_window(mixin, cls))
    install_registry.touched("kernels.window_rows")
    return True


def mark(language_model: Any) -> int:
    """Flag every projection and embedding head of ``language_model`` (and swap each, with the routed-expert gathers, to its owning
    subclass); return how many were flagged."""
    n = 0
    switch = _switch_bases()
    table = (
        (nn.QuantizedLinear, _QuantizedLinearRows, "__call__"),
        (nn.Linear, _LinearRows, "__call__"),
        (nn.QuantizedEmbedding, _QuantizedEmbeddingRows, "as_linear"),
        (nn.Embedding, _EmbeddingRows, "as_linear"),
    )
    for _, module in getattr(language_model, "named_modules", lambda: [])():
        for base, mixin, attr in table:
            if isinstance(module, base):
                setattr(module, _MARK, True)
                _own_call(module, base, mixin, attr)
                n += 1
                break
        else:
            for sbase in switch:
                if isinstance(module, sbase):
                    _own_call(module, sbase, _SwitchRows, "__call__")
                    break
        _bind_attention(module)
    return n


def _window_helper(helper: Any) -> Any:
    """``helper`` reading this module's ``mx``: one copy per upstream helper, so binding a model again is a no-op."""
    from ..blocks.owned import function_globals

    if helper.__globals__["mx"] is _STATE["mx"]:
        return helper
    copy = _HELPERS.get(helper)
    if copy is None or copy.__globals__["mx"] is not _STATE["mx"]:
        copy = _HELPERS[helper] = function_globals(helper, {"mx": _STATE["mx"]})
    return copy


def _bind_attention(module: Any) -> None:
    from ..blocks.owned import bind_globals

    replacements = {"mx": _STATE["mx"]}
    for cls in type(module).__mro__:
        for fn in vars(cls).values():
            if not isinstance(fn, types.FunctionType):
                continue
            helper = fn.__globals__.get("scaled_dot_product_attention")
            if isinstance(helper, types.FunctionType) and "mx" in helper.__globals__:
                replacements["scaled_dot_product_attention"] = _window_helper(helper)
    bind_globals(module, replacements, shared=True)


def _ring_class(cls: type) -> type:
    """One class for every ring of ``cls`` (a class for each cache costs each layer Python's specialized calls)."""
    from ..blocks.owned import shared_class

    ring = _RINGS.get(cls)
    if ring is None:
        ring = _RINGS[cls] = shared_class(cls, {})
    if ring.update_and_fetch is not _STATE["rotating"]:  # type: ignore[attr-defined]
        _PATCHES.setattr(ring, "update_and_fetch", _STATE["rotating"])
    return ring


def bind_cache(cache: Any) -> Any:
    """Own a new or APC-restored row's ring once, before it enters decode."""
    from mlx_vlm.models.cache import RotatingKVCache

    if isinstance(cache, (list, tuple)):
        for entry in cache:
            bind_cache(entry)
    elif isinstance(cache, RotatingKVCache):
        if type(cache).update_and_fetch is not _STATE["rotating"]:
            cache.__class__ = _ring_class(type(cache))
    elif hasattr(cache, "caches"):
        bind_cache(cache.caches)
    return cache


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


def _float_window(module: Any, x: mx.array, stock_one: Any) -> mx.array:
    """A bf16 float projection over a window of rows: the multi-row GEMV (weights read once, each row the bits of the
    one-row call) when the shape qualifies (``blocks.linear.float_rows_exact``), else one stock one-row call per row (counted)."""
    from ..blocks.linear import float_rows, float_rows_exact

    rows = _rows(x)
    flat = x.reshape(rows, x.shape[-1])
    if float_rows_exact(module, flat):
        return float_rows(module, flat).reshape(*x.shape[:-1], -1)
    _note("dense", module, x)
    return _per_row(stock_one, x)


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
    """Patch the SDPA function and ``RotatingKVCache`` once (chained over whatever is installed); False when already patched. The
    projection call sites are not patched: ``mark`` owns them per instance."""
    if _STATE["installed"]:
        return True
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

    _STATE["rotating"] = rotating_update
    _STATE["sdpa"] = sdpa
    fast = types.SimpleNamespace(**vars(mx.fast))
    fast.scaled_dot_product_attention = sdpa
    namespace = types.SimpleNamespace(**vars(mx))
    namespace.fast = fast
    _STATE["mx"] = namespace
    _STATE["installed"] = True
    _STATE["stock"] = (
        nn.QuantizedLinear.__call__,
        nn.Linear.__call__,
        nn.QuantizedEmbedding.as_linear,
        nn.Embedding.as_linear,
        stock_sdpa,
        stock_rotating,
    )
    return True


def uninstall() -> None:
    """Restore the calls installed over and put the swapped modules' own classes back (tests)."""
    _SWAPS.restore()
    if not _STATE["installed"]:
        return
    _STATE.pop("stock", None)
    _PATCHES.restore()
    _STATE["installed"] = False


install_registry.register(
    "kernels.window_rows", uninstall, patches=_PATCHES, active=_SWAPS.active
)
