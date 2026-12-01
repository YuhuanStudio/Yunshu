"""Per-layer declaration (MODM P0): every layer of the plan says, for attention / MLP / KV, whether a shared block runs it
(``block``), another named mechanism of the serving layer does (``served``) or the model's own forward does (``native``,
with the reason). A native layer is a fallback: counted through ``fallbacks.record`` and listed in the engagement log
and in the engine stats, never silent. Stdlib only (the registry module table and the catalog are data)."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Any

from .catalog import CATALOG

BlockKey = tuple[str, str]
BLOCK, SERVED, NATIVE = "block", "served", "native"


@dataclass(frozen=True)
class Declared:
    block: str
    kind: str
    state: str  # BLOCK | SERVED | NATIVE
    reason: str  # what runs it (SERVED) or why the model's own forward does (NATIVE); "" for BLOCK


def declare_choice(
    block: str,
    kind: str,
    unsupported: str,
    *,
    binds: Collection[BlockKey],
    registered: Collection[BlockKey],
    serves: Mapping[BlockKey, str],
    bound: Any = None,
    bind_keys: Collection[BlockKey] = (),
    index: int = 0,
) -> Declared:
    """``bound`` (the layer's ``BoundBlocks``) and ``bind_keys`` (the kinds the layer binds per module): a kind listed there
    whose bind did not produce a block on this layer (refused, failed, no module) is NATIVE, not BLOCK."""
    key = (block, kind)
    if (
        key in serves
    ):  # the family's own forward runs it through shared kernels: the plan's refusal is for the generic bind
        return Declared(block, kind, SERVED, serves[key])
    if unsupported:
        return Declared(block, kind, NATIVE, unsupported)
    if key in binds and key in registered:
        if (
            bound is not None
            and key in bind_keys
            and getattr(bound, block, lambda i: True)(index) is None
        ):
            return Declared(
                block,
                kind,
                NATIVE,
                f"{block}:{kind} bind refused or failed on layer {index} (see plan_bind_failed)",
            )
        return Declared(block, kind, BLOCK, "")
    spec = CATALOG.get(key)
    if spec is None:
        return Declared(block, kind, NATIVE, f"unknown block {block}:{kind}")
    if spec.served_by:
        return Declared(block, kind, SERVED, spec.served_by)
    if key in registered:
        return Declared(
            block,
            kind,
            NATIVE,
            f"{block}:{kind} is registered but this layer does not bind it",
        )
    return Declared(
        block, kind, NATIVE, spec.reason or f"no executable block for {block}:{kind}"
    )


def declare_layers(
    plan: Any,
    *,
    binds: Collection[BlockKey],
    registered: Collection[BlockKey],
    serves: Mapping[BlockKey, str] | None = None,
    bound: Any = None,
    bind_keys: Collection[BlockKey] = (),
) -> tuple[tuple[Declared, ...], ...]:
    """One tuple of three ``Declared`` (attention, mlp, kv) per plan layer, in plan order."""
    serves = serves or {}
    return tuple(
        tuple(
            declare_choice(
                name,
                choice.kind,
                choice.unsupported,
                binds=binds,
                registered=registered,
                serves=serves,
                bound=bound,
                bind_keys=bind_keys,
                index=layer.index,
            )
            for name, choice in layer.blocks()
        )
        for layer in plan.layers
    )


def summary(declared: tuple[tuple[Declared, ...], ...]) -> dict[str, dict[str, Any]]:
    """``{"attention:mla_attention": {"state": "native", "layers": 78, "reason": "..."}}`` over all layers."""
    out: dict[str, dict[str, Any]] = {}
    for layer in declared:
        for d in layer:
            row = out.setdefault(
                f"{d.block}:{d.kind}",
                {"state": d.state, "layers": 0, "reason": d.reason},
            )
            row["layers"] += 1
    return out


def report(
    declared: tuple[tuple[Declared, ...], ...], logger: Any, layer_name: str
) -> dict[str, dict[str, Any]]:
    """Log the declaration once and count one ``layer_native`` fallback per native layer choice (visible in the stats
    next to every other fallback). Returns the summary the engine keeps for its stats."""
    from .. import fallbacks

    rows = summary(declared)
    if not rows:
        fallbacks.record(
            "layer_declaration_missing",
            f"{layer_name}: the plan has no layers to declare",
        )
        return rows
    logger.info(
        "Layer blocks (%s, %d layers): %s",
        layer_name,
        len(declared),
        "; ".join(
            f"{key} x{row['layers']} {row['state']}"
            + (f" ({row['reason']})" if row["reason"] else "")
            for key, row in rows.items()
        ),
    )
    for layer in declared:
        for d in layer:
            if d.state == NATIVE:
                fallbacks.record(f"layer_native:{d.block}:{d.kind}", d.reason)
    return rows
