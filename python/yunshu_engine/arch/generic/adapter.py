"""The generic family as a FamilyAdapter (MODM M-1, DESIGN section 1): the layer stages as functions.

Each stage takes the layer first and reads the bound model as ``layer.lm`` and the per-layer state as ``layer.state``.

``probe`` returns a bool: the adapter claims a model; the per-layer LayerPlan is built by ``arch.plan_build`` (design wording
``LayerPlan | None`` is not used: the plan is needed by ``bind_blocks``, not by adapter selection).
"""

from __future__ import annotations

from typing import Any

from yunshu_engine.arch.adapter import FamilyAdapter, Stages
from yunshu_engine.round_driver import generic
from yunshu_engine.round_driver.layer import SCORING_SPAN, Drafters

from .. import registry
from ..registry import declaration


def new_cache(layer: Any) -> list:
    return generic.new_cache(layer.lm)  # driver.py:585 (_new_cache)


def drafters(
    layer: Any,
    model: Any,
    *,
    drafter: Any,
    dflash_drafter: Any,
    plain_verify: bool,
    kv_format: str,
) -> Drafters:
    if (
        drafter is not None
        or dflash_drafter is not None
        or any(a.probe(layer.lm) for a in registry.adapters() if a.exclusive)
    ):
        raise ValueError(
            "round driver: the generic layer takes no drafter and no Flash-Next model"
        )
    from yunshu_engine.blocks.copy_draft import WINDOW_DEPTH

    return Drafters(None, None, 0, copy_depth=WINDOW_DEPTH)


def decode_set(layer: Any, kv_format: str, dflash: Any = None) -> Any:
    return generic.GenericBatch(layer.lm, kv_format)


def admit(layer: Any, row: Any, req: Any) -> None:
    if req.prompt_kwargs is None:
        raise ValueError("generic round driver row: prompt_kwargs are required")
    row.features = generic.PromptFeatures(req.prompt_kwargs, len(req.ids))
    row.state = generic.RowState()


def prefill(
    layer: Any,
    row: Any,
    seg: Any,
    start: int,
    end: int,
    *,
    capture_ids: Any = (),
    captured: list | None = None,
) -> Any:
    # the model's own call: logits only for the span that ends the prompt
    return generic.prefill(layer.lm, row, start, end, layer.state.prefill_only)


def apc_view(layer: Any, cache: list) -> list:
    # the prefill-only slots stay out of snapshots (a restore re-expands from the compact cache)
    only = layer.state.prefill_only
    return generic.apc_view(cache, only.slots) if only is not None else cache


def apc_suffix(layer: Any) -> str:
    # Older generic reply checkpoints may contain suffix K rotated from zero after APC restore; never
    # reuse them after the fix. Upstream T>1 decode rounds differently: jump-forward gets its own key.
    from yunshu_engine import settings

    suffix = ":resume-rope-v2"
    if settings.get("YUNSHU_JUMP_FORWARD"):
        suffix += ":jump-forward"
    return suffix


def init(layer: Any, kw: dict) -> None:
    model_type = kw.get("model_type")
    if model_type is None:
        cfg = getattr(layer.lm, "config", None) or getattr(layer.lm, "args", None)
        model_type = getattr(cfg, "model_type", None)
    declared = declaration("PREFILL_ONLY_CACHES", model_type)
    layer.state.prefill_only = (
        generic.PrefillOnly(
            tuple(getattr(declared, "slots", ())), kw.get("prefill_only_room")
        )
        if declared is not None and bool(getattr(declared, "slots", ()))
        else None
    )


def supports(lm: Any) -> bool:
    # the fallback: the driver's generic arm is "neither Flash-Next nor packed" (engine: engine.py:2570)
    return True


ADAPTER = FamilyAdapter(
    name="generic",
    arch="generic",
    binds=frozenset(
        {
            ("attention", "plain_gqa"),
            ("attention", "staged_gqa"),
            ("attention", "qk_norm_gqa"),
            ("attention", "kv_shared_attention"),
            ("attention", "sliding_window_attention"),
            ("mlp", "swiglu_dense"),
            ("mlp", "geglu_dense"),
            ("mlp", "plain_mlp"),
            ("mlp", "gated_mlp"),
        }
    ),
    probe=supports,
    stages=Stages(
        decode_set=decode_set,
        prefill=prefill,
        new_cache=new_cache,
        drafters=drafters,
        admit=admit,
        apc_view=apc_view,
        apc_suffix=apc_suffix,
    ),
    init=init,
    aligned_spans=False,
    inline_tail_why="no tail pass exists: the generic layer runs the model's own stock forward on the absolute atom grid (not split-invariant), checkpoints are grid points; its recurrent caches have no interior capture hook",
    scoring_span=SCORING_SPAN,
    exclusive=False,
)
