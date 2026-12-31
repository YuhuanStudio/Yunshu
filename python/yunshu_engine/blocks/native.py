"""Generic-layer wrapper (MODM A1): a bound attention block called where the layer calls ``self_attn``.

``BlockedAttention`` replaces a decoder layer's ``self_attn`` by a module that runs ``bound.attention(i).native(x, mask,
cache)`` (the model's own per-row call convention) and falls back to the wrapped module when no block is bound. It shares
the wrapped module's children (same parameter names, no weight copies) and forwards every other attribute read to it, so
anything that inspects the layer (``n_heads``, ``scale``, ``rope`` ...) still works. ``install`` swaps the bound layers
and returns a handle whose ``restore`` puts the original modules back.
"""

from __future__ import annotations

import weakref
from typing import Any, cast

import mlx.nn as nn

from .. import engagement
from . import bind
from .rows import Rows, has_rows
from .stage_names import attention_attr


def unwrap(module: Any) -> Any:
    """The module a ``BlockedAttention`` / ``BlockedMLP`` wraps, else ``module`` itself: a decode loop that reads the module's
    attributes every round takes the original, so the wrapper costs it nothing."""
    return bind.unwrapped(module)


def _adopt(wrapper: Any, module: Any) -> None:
    """Copy the wrapped module's plain attributes (``n_heads``, ``scale``, ``rope`` ...) into the wrapper's own dict: a read
    is then one dict hit, not a Python ``__getattr__`` call (the refequiv host-time diff of the first version was exactly
    those forwarded reads: 1344 calls per round on a 28-layer model)."""
    own = wrapper.__dict__
    for key, value in module.__dict__.items():
        if not key.startswith("_") and key not in own:
            own[key] = value


class _Wrapper(nn.Module):
    """Shared by the two wrappers: reads fall through to the wrapped module, and every child / parameter WRITE lands on
    the wrapped module too. The blocks and the dense decode read the wrapped module's own children, so a later
    ``setattr(layer.self_attn, "q_proj", RowLoRALinear)`` (per-request LoRA, loaded after the layer is built) or a
    ``model.update(...)`` of a direct parameter must reach it, not only the wrapper's dict."""

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            wrapped = self.__dict__.get("_wrapped")
            if wrapped is None:
                raise
            return getattr(wrapped, name)

    def __setitem__(self, key: Any, value: Any) -> None:
        super().__setitem__(key, value)
        wrapped = self.__dict__.get("_wrapped")
        if wrapped is not None:
            wrapped[key] = value

    def __delitem__(self, key: Any) -> None:
        super().__delitem__(key)
        wrapped = self.__dict__.get("_wrapped")
        if wrapped is not None:
            wrapped.pop(key, None)


_SIGNATURES: weakref.WeakKeyDictionary[type, tuple[bool, frozenset[str]] | None] = (
    weakref.WeakKeyDictionary()
)


def _takes_keywords(block: Any, kw: dict) -> bool:
    """Whether ``block.native`` accepts every keyword the layer passed (a ``**kwargs`` catch-all or each name). The signature is read once per
    block class: this runs on every layer of every decode step."""
    import inspect

    if "position_embeddings" in kw:
        # the keyword is in the native signature, but only a block over a multimodal-rotary module can use it (a module that merely takes
        # position_embeddings keeps its own forward: the Qwen3-Omni load failure)
        takes = getattr(block, "takes_position_embeddings", None)
        if takes is not None and not takes():
            return False

    cls = type(block)
    if cls not in _SIGNATURES:
        try:
            params = inspect.signature(block.native).parameters
            _SIGNATURES[cls] = (
                any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()),
                frozenset(params),
            )
        except (TypeError, ValueError):
            _SIGNATURES[cls] = None
    known = _SIGNATURES[cls]
    if known is None:
        return False
    return known[0] or all(k in known[1] for k in kw)


_POSITIONAL: dict[Any, bool] = {}


def _positions_follow_cache(module: Any) -> bool:
    """Whether the module's call is ``(x, mask, cache, position_ids)``: a third positional argument after x is then the position ids, which
    the block's native call takes by keyword (a module whose first argument after x is something else, an attention scale, is not)."""
    import inspect

    cls = type(module)
    if cls not in _POSITIONAL:
        try:
            names = list(inspect.signature(cls.__call__).parameters)[1:5]
        except (TypeError, ValueError):
            names = []
        _POSITIONAL[cls] = names == ["x", "mask", "cache", "position_ids"]
    return _POSITIONAL[cls]


class BlockedAttention(_Wrapper):
    def __init__(self, module: Any, bound: Any, index: int):
        super().__init__()
        object.__setattr__(self, "_wrapped", module)
        object.__setattr__(self, "_bound", bound)
        object.__setattr__(self, "_index", int(index))
        for key, value in module.items():  # shared references: same parameter tree
            self[key] = value
        _adopt(self, module)

    def __call__(self, x: Any, *args: Any, **kw: Any) -> Any:
        block = self._bound.attention(self._index)
        if block is not None and (args or kw) and has_rows(args, kw):
            return self._rows_call(block, x, args, kw)
        if (
            len(args) == 3
            and block is not None
            and "position_ids" not in kw
            and _positions_follow_cache(self._wrapped)
        ):
            args, kw = args[:2], {**kw, "position_ids": cast(Any, args)[2]}
        if block is not None and kw and not _takes_keywords(block, kw):
            args_fit = False  # the layer passes keywords (position_ids ...) the block's native call does not take
        else:
            args_fit = len(args) <= 2
        if block is None or not args_fit:
            if block is not None:
                # a layer that passes more than (mask, cache) after x (ministral3: an attention scale first) is not the
                # convention the block's native call reads: the model's own module runs
                from .. import fallbacks

                fallbacks.record(
                    "native_attention_signature",
                    f"{type(self._wrapped).__name__} is called with {len(args)} positional arguments and keywords {sorted(kw)} after x",
                )
            return self._wrapped(x, *args, **kw)
        mask = args[0] if args else kw.pop("mask", None)
        cache = args[1] if len(args) > 1 else kw.pop("cache", None)
        engagement.count(f"{block.kind}_native")
        return block.native(x, mask, cache, **kw)

    def _rows_call(self, block: Any, x: Any, args: tuple, kw: dict) -> Any:
        """The stacked decoder-layer call (``kernels.layer_rows``): ``mask`` / ``cache`` / ``shared_kv`` / ``offset`` arrive as ``Rows``."""
        kw = dict(kw)
        mask = args[0] if args else kw.pop("mask", None)
        cache = args[1] if len(args) > 1 else kw.pop("cache", None)
        shared = kw.pop("shared_kv", None)
        offset = kw.pop("offset", None)
        n = len(cache.items)
        extra = {}
        for name in ("position_ids", "position_embeddings"):
            carried = kw.pop(name, None)
            if isinstance(carried, Rows) and any(
                item is not None for item in carried.items
            ):
                extra[name] = carried.items
        engagement.count(f"{block.kind}_native_rows")
        return block.native_rows(
            x,
            mask.items if isinstance(mask, Rows) else [mask] * n,
            cache.items,
            shared.items if isinstance(shared, Rows) else [shared] * n,
            offset.items if isinstance(offset, Rows) else [offset] * n,
            **extra,
        )


class Installed:
    """What ``install`` swapped; ``restore`` puts the model's own ``self_attn`` back on every swapped layer (idempotent, any handle order)."""

    def __init__(self) -> None:
        self.swaps: list[
            tuple[Any, Any, str]
        ] = []  # (layer, the model's own module, the attribute it sits under)

    @property
    def count(self) -> int:
        return len(self.swaps)

    def restore(self) -> None:
        for layer, original, attr in reversed(self.swaps):
            setattr(
                layer, attr, bind.unwrapped(original)
            )  # the model's own module whatever order handles restore in
        self.swaps = []


def install(layers: list, bound: Any) -> Installed:
    """Swap ``self_attn`` of every layer whose attention is bound for a ``BlockedAttention``."""
    handle = Installed()
    for i, layer in enumerate(layers):
        if bound.attention(i) is None:
            continue
        attr = attention_attr(layer) or "self_attn"
        original = getattr(
            layer, attr
        )  # restore puts back what was there; a layer bound again wraps the model's module, not a wrapper
        setattr(layer, attr, BlockedAttention(bind.unwrapped(original), bound, i))
        handle.swaps.append((layer, original, attr))
    return handle


class BlockedMLP(_Wrapper):
    """``BlockedAttention`` for the layer's ``mlp``: runs ``bound.mlp(i).native(x)``, or the wrapped module if none."""

    def __init__(self, module: Any, bound: Any, index: int):
        super().__init__()
        object.__setattr__(self, "_wrapped", module)
        object.__setattr__(self, "_bound", bound)
        object.__setattr__(self, "_index", int(index))
        for key, value in module.items():
            self[key] = value
        _adopt(self, module)

    def __call__(self, x: Any) -> Any:
        block = self._bound.mlp(self._index)
        if block is None:
            return self._wrapped(x)
        engagement.count(f"{block.kind}_native")
        return block.native(x)


class InstalledMLP(Installed):
    def restore(self) -> None:
        for layer, original in reversed(self.swaps):
            layer.mlp = bind.unwrapped(original)
        self.swaps = []


def install_mlp(layers: list, bound: Any) -> InstalledMLP:
    """Swap ``mlp`` of every layer whose MLP is bound for a ``BlockedMLP``."""
    handle = InstalledMLP()
    for i, layer in enumerate(layers):
        if bound.mlp(i) is None:
            continue
        original = layer.mlp
        layer.mlp = BlockedMLP(bind.unwrapped(original), bound, i)
        cast(Any, handle.swaps).append((layer, original))
    return handle
