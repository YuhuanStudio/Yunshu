"""Name-keyed model patches (applied at load time): family patch functions, their name hints, and the Qwen4 checkpoint split.

``HINTS`` is ordered: the first pattern matching the lower-cased model name picks the key, and ``TABLE`` maps the
key to the patch function. ``yunshu_engine.model_patches`` keeps the generic loop that applies the picked patches.
"""

from __future__ import annotations

import re
from typing import Any

from yunshu_engine.model_patches import _get_config

# ── DeepSeek V4 Patches ────────────────────────────────────────────────────


def _apply_deepseek_patches(model: Any, tokenizer: Any) -> list[str]:
    patches: list[str] = []

    # Patch 1: Ensure proper chat template with thinking support
    if tokenizer is not None:
        template = getattr(tokenizer, "chat_template", None)
        if template and "{{" in str(template):
            # DeepSeek V4 uses specific template format
            if hasattr(tokenizer, "_yunshu_patched"):
                return patches
            original = tokenizer.chat_template
            tokenizer._yunshu_original_template = original
            tokenizer._yunshu_patched = True
            patches.append("deepseek_chat_template")

    # Patch 2: MLA (Multi-Head Latent Attention) cache format hint
    config = _get_config(model)
    if config is not None:
        # DeepSeek V4 uses MLA which compresses KV into latent vectors
        # This flag tells the KV cache manager to use the compact format
        if hasattr(config, "kv_lora_rank"):
            model._yunshu_mla_mode = True
            patches.append("deepseek_mla_cache")

    # Patch 3: Set proper RoPE scaling for long context
    if config is not None:
        rope_scaling = getattr(config, "rope_scaling", None)
        if rope_scaling and isinstance(rope_scaling, dict):
            model._yunshu_rope_scaling = rope_scaling
            patches.append("deepseek_rope_scaling")

    return patches


# ── Qwen 3.5 Patches ──────────────────────────────────────────────────────


def _apply_qwen35_patches(model: Any, tokenizer: Any) -> list[str]:
    patches: list[str] = []

    config = _get_config(model)
    if config is None:
        return patches

    # Patch 1: YARN RoPE scaling for extended context
    rope_scaling = getattr(config, "rope_scaling", None)
    if rope_scaling and isinstance(rope_scaling, dict):
        scaling_type = rope_scaling.get("type") or rope_scaling.get("rope_type") or ""
        if scaling_type.lower() in ("yarn", "longrope"):
            model._yunshu_yarn_enabled = True
            model._yunshu_yarn_params = rope_scaling
            patches.append("qwen35_yarn_rope")

    # Patch 2: Dual chunk attention optimization
    # Qwen 3.5 uses dual chunk attention for long sequences
    max_position = getattr(config, "max_position_embeddings", 0)
    if max_position > 32768:
        model._yunshu_dual_chunk = True
        model._yunshu_dual_chunk_threshold = 32768
        patches.append("qwen35_dual_chunk")

    # Patch 3: MTP (Multi-Token Prediction) head detection
    # Qwen 3.5 models may have MTP heads for speculative decoding
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        num_layers = (
            len(model.model.layers) if hasattr(model.model.layers, "__len__") else 0
        )
        expected = getattr(config, "num_hidden_layers", 0)
        if num_layers > expected:
            model._yunshu_mtp_heads = num_layers - expected
            patches.append("qwen35_mtp_detect")

    return patches


# ── Gemma Patches ──────────────────────────────────────────────────────────


def _apply_gemma_patches(model: Any, tokenizer: Any) -> list[str]:
    patches = []

    config = _get_config(model)

    # Patch 1: Gemma uses different logit softcap
    if config is not None:
        softcap = getattr(config, "attn_logit_softcapping", None)
        if softcap is not None:
            model._yunshu_attn_softcap = softcap
            patches.append("gemma_attn_softcap")

        final_softcap = getattr(config, "final_logit_softcapping", None)
        if final_softcap is not None:
            model._yunshu_final_softcap = final_softcap
            patches.append("gemma_final_softcap")

    return patches


# ── Registry ───────────────────────────────────────────────────────────────

# Lower-cased model name -> key; first match wins (the old if/elif order).
HINTS: list[tuple[re.Pattern, str]] = [
    (re.compile("deepseek"), "deepseek"),
    (re.compile(r"(?=.*qwen)(?=.*(?:3\.5|3-5|3_5))", re.DOTALL), "qwen35"),
    (re.compile("gemma"), "gemma"),
]

TABLE: dict[str, Any] = {
    "deepseek": _apply_deepseek_patches,
    "qwen35": _apply_qwen35_patches,
    "gemma": _apply_gemma_patches,
}


# ── Qwen4 checkpoint split ─────────────────────────────────────────────────


def sanitize_qwen4_checkpoint(
    model: Any, weights: dict, *, prepare: Any = None
) -> tuple[dict, dict]:
    """Keep the native head separate while upstream sanitizes target weights.

    The target has no MTP parameters: retaining them in its parameter tree
    would defeat strict loading. Return them to the caller for the independently
    loaded drafter instead of letting qwen4_exp.sanitize discard them.
    """
    prefixes = ("mtp.", "language_model.mtp.", "model.mtp.")
    head = {}
    target = {}
    for key, value in weights.items():
        prefix = next((p for p in prefixes if key.startswith(p)), None)
        if prefix is None:
            target[key] = value
        else:
            name = key[len(prefix) :]
            if name in head:
                raise ValueError(f"Duplicate Qwen4 MTP tensor: {name}")
            head[name] = value
    return (prepare or model.sanitize)(target), head
