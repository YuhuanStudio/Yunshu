"""Model-specific patches for DeepSeek V4 and Qwen 3.5 attention optimization.

Model families sometimes need runtime patches for:
1. Tokenizer behavior (special token handling, chat template fixes)
2. Attention optimization (Qwen 3.5 YARN/RoPE scaling)
3. Cache format adjustments (DeepSeek MLA cache layout)

These patches are applied at model load time and are reversible. The patch functions and the name hints that pick
them live in ``yunshu_engine.arch.formats.model_patches``; this module keeps the generic loop.
"""

import logging
from typing import Any

from yunshu_engine.arch import formats

logger = logging.getLogger(__name__)


def apply_model_patches(model: Any, tokenizer: Any, model_name: str) -> list[str]:
    """Apply model-specific patches based on model name.

    Returns list of applied patch names.
    """
    patches = []
    key = formats.match("model_patches", model_name.lower())
    if key is not None:
        patches.extend(formats.table("model_patches")[key](model, tokenizer))

    if patches:
        logger.info(f"Applied model patches for {model_name}: {patches}")
    return patches


# ── Helpers ────────────────────────────────────────────────────────────────────


def _get_config(model: Any) -> Any:
    """Extract model config from various model object formats."""
    if model is None:
        return None
    config = getattr(model, "config", None)
    if config is None:
        config = getattr(model, "args", None)
    if config is None and hasattr(model, "model"):
        config = getattr(model.model, "config", None)
    return config


def detect_model_family(model_name: str) -> str:
    """Detect model family from model name."""
    name_lower = model_name.lower()
    if "deepseek" in name_lower:
        return "deepseek"
    if "qwen" in name_lower:
        return "qwen"
    if "gemma" in name_lower:
        return "gemma"
    if "llama" in name_lower:
        return "llama"
    if "glm" in name_lower:
        return "glm"
    if "mistral" in name_lower or "mixtral" in name_lower:
        return "mistral"
    if "phi" in name_lower:
        return "phi"
    return "generic"


def get_model_capabilities(model: Any, model_name: str) -> dict[str, Any]:
    """Detect model capabilities from config."""
    config = _get_config(model)
    if config is None:
        return {"family": detect_model_family(model_name)}

    caps: dict[str, Any] = {
        "family": detect_model_family(model_name),
        "num_layers": getattr(config, "num_hidden_layers", 0),
        "num_heads": getattr(config, "num_attention_heads", 0),
        "num_kv_heads": getattr(config, "num_key_value_heads", 0),
        "hidden_size": getattr(config, "hidden_size", 0),
        "max_position": getattr(config, "max_position_embeddings", 0),
        "vocab_size": getattr(config, "vocab_size", 0),
        "model_type": getattr(config, "model_type", ""),
    }

    # Derived
    if caps["num_heads"] and caps["hidden_size"]:
        caps["head_dim"] = caps["hidden_size"] // caps["num_heads"]

    # Special features
    if getattr(config, "rope_scaling", None):
        caps["rope_scaling"] = config.rope_scaling
    if getattr(config, "attention_bias", False):
        caps["attention_bias"] = True
    if getattr(config, "mlp_bias", False):
        caps["mlp_bias"] = True

    # MoE
    num_experts = getattr(config, "num_local_experts", 0)
    if num_experts:
        caps["moe_experts"] = num_experts
        caps["moe_top_k"] = getattr(config, "num_experts_per_tok", 2)

    return caps
