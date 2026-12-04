"""Assemble a LayerPlan from the per-block probes (MODM DESIGN section 2, M-5). Stdlib only; no mlx import."""

from __future__ import annotations

import contextlib
import weakref
from dataclasses import replace
from typing import Any

from yunshu_engine import fallbacks
from yunshu_engine.arch.plan import BlockChoice, LayerPlan, LayerSpec
from yunshu_engine.arch.plan_probes.attention import attention_kind
from yunshu_engine.arch.plan_probes.kv import kv_kind
from yunshu_engine.arch.plan_probes.mlp import mlp_kind
from yunshu_engine.blocks.decoder import decoder_layers


def _as_dict(cfg: Any) -> dict:
    if isinstance(cfg, dict):
        return cfg
    try:
        return dict(vars(cfg))
    except TypeError:
        return {}


_CHECKPOINT_CONFIGS: dict[
    int, tuple[Any, dict | None]
] = {}  # id(model) -> (the model or a weak reference to it, text config)
# keys an mlx-lm / mlx-vlm args class may drop that the probes must read from the checkpoint's own config.json
_CHECKPOINT_KEYS = ("hidden_activation", "hidden_act")


def register_checkpoint_config(config: dict, *models: Any) -> None:
    """Remember the checkpoint's config.json (text part) for ``models``: ``text_config`` fills the keys in
    ``_CHECKPOINT_KEYS`` from it when the loaded args class has no such field (mlx-lm's gemma3_text args carry no
    ``hidden_activation`` while its MLP hard-codes the tanh GELU the config names)."""
    text = (
        config.get("text_config")
        if isinstance(config.get("text_config"), dict)
        else config
    )
    for model in models:
        if model is None:
            continue
        key = id(model)
        holder: Any = model  # a model that cannot be weakly referenced is held by its entry (never matched by a reused id)
        with contextlib.suppress(TypeError):
            holder = weakref.ref(model)
            weakref.finalize(model, _CHECKPOINT_CONFIGS.pop, key, None)
        _CHECKPOINT_CONFIGS[key] = (holder, text)


def _checkpoint_of(lm: Any) -> dict | None:
    """The registered config of THIS model: an entry whose object is gone (an id the allocator handed to a new object) is not a match."""
    entry = _CHECKPOINT_CONFIGS.get(id(lm))
    if entry is None:
        return None
    holder, text = entry
    owner = holder() if isinstance(holder, weakref.ReferenceType) else holder
    return text if owner is lm else None


def text_config(lm: Any, cfg: Any = None) -> dict:
    """The text-config dict the probes read: ``cfg`` when given, else the first of ``lm.args`` / ``lm.config`` that carries
    the decoder's own keys (a wrapper config holds them under ``text_config``: Flash-Next's ``lm.config`` is the model
    config, its ``lm.args`` the text one)."""
    candidates = (
        [cfg]
        if cfg is not None
        else [getattr(lm, "args", None), getattr(lm, "config", None)]
    )
    for candidate in candidates:
        if candidate is None:
            continue
        found = _as_dict(candidate)
        inner = found.get("text_config")
        if inner is not None and "hidden_size" not in found:
            found = _as_dict(inner)
        if "hidden_size" in found or cfg is not None:
            checkpoint = _checkpoint_of(lm)
            if checkpoint:
                for key in _CHECKPOINT_KEYS:
                    if not found.get(key) and checkpoint.get(key):
                        found = {**found, key: checkpoint[key]}
            return found
    # no candidate carries the decoder's keys (a wrapper-only args class): the checkpoint's own text config, never a silent {}
    checkpoint = _checkpoint_of(lm)
    return dict(checkpoint) if checkpoint else {}


from ..blocks.stage_names import attention_attr  # noqa: E402


def build_plan(lm: Any, cfg: Any = None) -> LayerPlan:
    """One LayerSpec per decoder layer: attention, MLP and KV choices from the probe tables."""
    config = text_config(lm, cfg)
    specs = []
    for index, layer in enumerate(decoder_layers(lm)):
        name = attention_attr(layer)
        module = getattr(layer, name, None) if name else None
        mlp_module = getattr(layer, "mlp", None)
        attention = attention_kind(module, config, index)
        mlp = mlp_kind(mlp_module, config, index)
        kv = kv_kind(attention, module, config, index)
        specs.append(LayerSpec(index=index, attention=attention, mlp=mlp, kv=kv))
    return LayerPlan(layers=tuple(specs))


def plan_alignment(lm: Any, cfg: Any = None) -> int:
    """Prefill alignment the plan allows: 64 iff every block is split invariant and supported, else 0."""
    return build_plan(lm, cfg).prefill_alignment


# The block kinds the installed split-invariant prefill kernels cover (DESIGN section 2): a family's split install
# (``LoadHooks.install_split_prefill``) pads every projection to its calibrated floor, runs
# the recurrence / attention at the long kernels' arithmetic and cuts prompts on 64-aligned checkpoints, whatever block
# runs. Only the Qwen3.5 and Flash-Next installs remain (the generic-layer split was deleted 2026-11-24, so its window / MLA
# kinds are no longer claimed); an unsupported block is never covered.
SPLIT_COVERED: frozenset[tuple[str, str]] = frozenset(
    {
        ("attention", "gated_delta"),
        ("attention", "gated_qk_norm_gqa"),
        ("attention", "qk_norm_gqa"),
        ("attention", "plain_gqa"),
        ("mlp", "swiglu_dense"),
        ("mlp", "geglu_dense"),
        ("mlp", "swiglu_fused_dense"),
        ("mlp", "routed_moe"),
        ("kv", "recurrent_state"),
        ("kv", "slot_ragged"),
    }
)


def apply_split(plan: LayerPlan, installed: bool) -> LayerPlan:
    """The plan with ``split_invariant`` set on every supported choice the installed split kernels cover. Nothing is
    claimed when the family did not install them: the probes alone never mark a block split invariant."""
    if not installed:
        return plan

    def mark(block: str, choice: BlockChoice) -> BlockChoice:
        covered = not choice.unsupported and (block, choice.kind) in SPLIT_COVERED
        return replace(choice, split_invariant=covered)

    return LayerPlan(
        layers=tuple(
            replace(
                layer,
                attention=mark("attention", layer.attention),
                mlp=mark("mlp", layer.mlp),
                kv=mark("kv", layer.kv),
            )
            for layer in plan.layers
        )
    )


def plan_for_engine(
    lm: Any, cfg: Any = None, split_installed: bool = False
) -> tuple[LayerPlan, int]:
    """(plan, prefill alignment) from one build, for the engine to hold. ``split_installed``: the family's split
    prefill kernels are installed (the engine's load split decision, ``Engine._split_prefill``), which is what makes a plan
    split invariant: the alignment is 64 only when they are AND every block of every layer is covered."""
    plan = apply_split(build_plan(lm, cfg), split_installed)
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
