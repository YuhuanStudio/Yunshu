"""Generic-layer wrapper (MODM A1): a bound attention block called where the layer calls ``self_attn``.

``BlockedAttention`` replaces a decoder layer's ``self_attn`` by a module that runs ``bound.attention(i).native(x, mask,
cache)`` (the model's own per-row call convention) and falls back to the wrapped module when no block is bound. It shares
the wrapped module's children (same parameter names, no weight copies) and forwards every other attribute read to it, so
anything that inspects the layer (``n_heads``, ``scale``, ``rope`` ...) still works. ``install`` swaps the bound layers
and returns a handle whose ``restore`` puts the original modules back.
"""

from __future__ import annotations

from typing import Any

import mlx.nn as nn

from .. import engagement
from . import bind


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


class BlockedAttention(nn.Module):
    def __init__(self, module: Any, bound: Any, index: int):
        super().__init__()
        object.__setattr__(self, "_wrapped", module)
        object.__setattr__(self, "_bound", bound)
        object.__setattr__(self, "_index", int(index))
        for key, value in module.items():  # shared references: same parameter tree
            self[key] = value
        _adopt(self, module)

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            wrapped = self.__dict__.get("_wrapped")
            if wrapped is None:
                raise
            return getattr(wrapped, name)

    def __call__(self, x: Any, mask: Any = None, cache: Any = None, **kw: Any) -> Any:
        block = self._bound.attention(self._index)
        if block is None:
            return self._wrapped(x, mask, cache, **kw)
        engagement.count(f"{block.kind}_native")
        return block.native(x, mask, cache, **kw)


class Installed:
    """What ``install`` swapped; ``restore`` puts every original ``self_attn`` back (idempotent)."""

    def __init__(self) -> None:
        self.swaps: list[tuple[Any, Any]] = []

    @property
    def count(self) -> int:
        return len(self.swaps)

    def restore(self) -> None:
        for layer, original in self.swaps:
            layer.self_attn = original
        self.swaps = []


def install(layers: list, bound: Any) -> Installed:
    """Swap ``self_attn`` of every layer whose attention is bound for a ``BlockedAttention``."""
    handle = Installed()
    for i, layer in enumerate(layers):
        if bound.attention(i) is None:
            continue
        original = layer.self_attn  # restore puts back what was there; a layer bound again wraps the model's module, not a wrapper
        layer.self_attn = BlockedAttention(bind.unwrapped(original), bound, i)
        handle.swaps.append((layer, original))
    return handle


class BlockedMLP(nn.Module):
    """``BlockedAttention`` for the layer's ``mlp``: runs ``bound.mlp(i).native(x)``, or the wrapped module if none."""

    def __init__(self, module: Any, bound: Any, index: int):
        super().__init__()
        object.__setattr__(self, "_wrapped", module)
        object.__setattr__(self, "_bound", bound)
        object.__setattr__(self, "_index", int(index))
        for key, value in module.items():
            self[key] = value
        _adopt(self, module)

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            wrapped = self.__dict__.get("_wrapped")
            if wrapped is None:
                raise
            return getattr(wrapped, name)

    def __call__(self, x: Any) -> Any:
        block = self._bound.mlp(self._index)
        if block is None:
            return self._wrapped(x)
        engagement.count(f"{block.kind}_native")
        return block.native(x)


class InstalledMLP(Installed):
    def restore(self) -> None:
        for layer, original in self.swaps:
            layer.mlp = original
        self.swaps = []


def install_mlp(layers: list, bound: Any) -> InstalledMLP:
    """Swap ``mlp`` of every layer whose MLP is bound for a ``BlockedMLP``."""
    handle = InstalledMLP()
    for i, layer in enumerate(layers):
        if bound.mlp(i) is None:
            continue
        original = layer.mlp
        layer.mlp = BlockedMLP(bind.unwrapped(original), bound, i)
        handle.swaps.append((layer, original))
    return handle
