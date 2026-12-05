"""The per-layer bind point (MODM A0): the plan's blocks, instantiated once at load for the layers a family adapter serves.

``bind_plan`` walks a ``LayerPlan``; for every ``(block, kind)`` the adapter lists in ``binds`` it asks the executable
registry for the class and binds it to that layer's own module (``cls.bind(module, cfg, index)``: no weight is copied, the
block reads the module's attributes), so a served forward calls ``bound.attention(i)`` / ``bound.mlp(i)`` instead of
``module(x)``. A choice the adapter did not list stays ``None``; a listed one with no executable block, an unsupported
choice or a failing bind also stays ``None`` (the forward then runs the module) and is counted as a ``plan_bind_failed``
fallback. Stdlib only here; the block modules do their own imports.

A bound block exposes ``decode(x, spans, lane, cache)`` (the lane / verify kernels: today the block's ``__call__``) and,
for a family whose prefill is split invariant, ``prefill(...)`` (the split kernels); the forward picks by phase and never
branches on a split flag (DESIGN: plan-selected kernels at load).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from .. import fallbacks
from . import registry
from .stage_names import attention_attr

logger = logging.getLogger(__name__)

BlockKey = tuple[str, str]  # (block, kind): ("attention", "plain_gqa")


@dataclass(frozen=True)
class BoundLayer:
    index: int
    attention: Any = None
    mlp: Any = None


@dataclass(frozen=True)
class BoundBlocks:
    layers: tuple[BoundLayer, ...] = ()

    def attention(self, index: int) -> Any:
        return self.layers[index].attention if index < len(self.layers) else None

    def mlp(self, index: int) -> Any:
        return self.layers[index].mlp if index < len(self.layers) else None

    def engaged(self) -> dict[str, int]:
        """Bound block count per ``block:kind`` (the engagement record logged at load)."""
        out: dict[str, int] = {}
        for layer in self.layers:
            for name in ("attention", "mlp"):
                block = getattr(layer, name)
                if block is not None:
                    key = f"{name}:{block.kind}"
                    out[key] = out.get(key, 0) + 1
        return out


def unwrapped(module: Any) -> Any:
    """The module under any ``BlockedAttention`` / ``BlockedMLP`` wrappers (a layer bound twice carries wrappers of
    wrappers), else ``module`` itself: a block binds to the model's own module, never to a swapped-in wrapper."""
    while module is not None:
        inner = getattr(module, "__dict__", {}).get("_wrapped")
        if inner is None:
            return module
        module = inner
    return module


def _modules(layer: Any) -> dict[str, Any]:
    name = attention_attr(layer)
    attention = getattr(layer, name, None) if name else None
    return {
        "attention": unwrapped(attention),
        "mlp": unwrapped(getattr(layer, "mlp", None)),
    }


def bind_plan(
    layers: list, plan: Any, cfg: Any, binds: frozenset[BlockKey]
) -> BoundBlocks:
    """Bind the plan's listed blocks to ``layers`` (the decoder's own layer modules, in plan order)."""
    if not binds:
        return BoundBlocks()
    bound: list[BoundLayer] = []
    for layer, spec in zip(layers, plan.layers, strict=True):
        modules = _modules(layer)
        made: dict[str, Any] = {}
        for name, choice in spec.blocks():
            if name not in modules or (name, choice.kind) not in binds:
                continue
            reason = choice.unsupported
            if not reason and modules[name] is None:
                reason = f"layer {spec.index} has no {name} module"
            if not reason and registry.get(name, choice.kind) is None:
                reason = f"no executable {name} block for kind {choice.kind!r}"
            if not reason:
                try:
                    made[name] = registry.bind(
                        name, choice.kind, modules[name], cfg, spec.index
                    )
                except (
                    Exception
                ) as exc:  # a block that cannot bind keeps the module's own forward
                    reason = f"{type(exc).__name__}: {exc}"
            if reason:
                fallbacks.record("plan_bind_failed", f"{name}:{choice.kind}: {reason}")
        bound.append(BoundLayer(spec.index, made.get("attention"), made.get("mlp")))
    result = BoundBlocks(tuple(bound))
    logger.info("plan blocks bound: %s", result.engaged() or "none")
    return result
