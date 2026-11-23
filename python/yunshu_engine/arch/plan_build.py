"""Assemble a LayerPlan from the per-block probes (MODM DESIGN section 2, M-5). Stdlib only; no mlx import."""

from __future__ import annotations

from typing import Any

from yunshu_engine import fallbacks
from yunshu_engine.arch.plan import LayerPlan, LayerSpec
from yunshu_engine.arch.plan_probes.attention import attention_kind
from yunshu_engine.arch.plan_probes.kv import kv_kind
from yunshu_engine.arch.plan_probes.mlp import mlp_kind


def decoder_parts(lm: Any) -> tuple[Any, Any]:
    """(decoder body, the module that owns ``lm_head`` or None): ``lm`` is an mlx-lm ``Model`` (body in ``.model``),
    possibly wrapped by ``TextLM`` (whose ``.model`` is that ``Model``). The one walk the dense layer and the plan share."""
    top = lm
    if hasattr(top, "model") and hasattr(top.model, "model"):
        top = top.model
    return getattr(top, "model", top), top


def decoder_layers(lm: Any) -> list:
    """The decoder layers of ``lm`` (empty when the object has no decoder body)."""
    return list(getattr(decoder_parts(lm)[0], "layers", None) or ())


def text_config(lm: Any, cfg: Any = None) -> dict:
    """The text-config dict the probes read: ``cfg`` when given, else ``lm.config`` / ``lm.args`` as a dict."""
    if cfg is None:
        cfg = getattr(lm, "config", None) or getattr(lm, "args", None)
    if cfg is None:
        return {}
    if isinstance(cfg, dict):
        return cfg
    try:
        return dict(vars(cfg))
    except TypeError:
        return {}


def build_plan(lm: Any, cfg: Any = None) -> LayerPlan:
    """One LayerSpec per decoder layer: attention, MLP and KV choices from the probe tables."""
    config = text_config(lm, cfg)
    specs = []
    for index, layer in enumerate(decoder_layers(lm)):
        module = getattr(layer, "self_attn", None)
        if module is None:
            module = getattr(layer, "linear_attn", None)
        mlp_module = getattr(layer, "mlp", None)
        attention = attention_kind(module, config, index)
        mlp = mlp_kind(mlp_module, config, index)
        kv = kv_kind(attention, module, config, index)
        specs.append(LayerSpec(index=index, attention=attention, mlp=mlp, kv=kv))
    return LayerPlan(layers=tuple(specs))


def plan_alignment(lm: Any, cfg: Any = None) -> int:
    """Prefill alignment the plan allows: 64 iff every block is split invariant and supported, else 0."""
    return build_plan(lm, cfg).prefill_alignment


def plan_for_engine(lm: Any, cfg: Any = None) -> tuple[LayerPlan, int]:
    """(plan, prefill alignment) from one build, for the engine to hold."""
    plan = build_plan(lm, cfg)
    return plan, plan.prefill_alignment


def log_plan(plan: LayerPlan, logger: Any) -> None:
    """Log the plan summary once, and count one ``plan_unsupported`` fallback per distinct unsupported reason."""
    logger.info(plan.summary())
    reasons: dict[str, None] = {}
    for layer in plan.layers:
        for _, choice in layer.blocks():
            if choice.unsupported:
                reasons.setdefault(choice.unsupported, None)
    for reason in reasons:
        fallbacks.record("plan_unsupported", lambda r=reason: r)
