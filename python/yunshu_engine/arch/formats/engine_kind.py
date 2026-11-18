"""Engine-kind names for model detection: the mlx-lm / mlx-vlm model_type remap and lists, and the embedding engine per model_type.

``model_manager`` asks these lookups instead of carrying the names. Every lookup is exact: callers normalise the
model_type the way they always did (``_detect_model_type`` lower-cases and swaps ``-`` for ``_``; the embedding
check compares the raw config value), and nothing here changes that.
"""

from __future__ import annotations

from typing import Any

# mlx-lm's MODEL_REMAPPING (subset we need to replicate for probing): model_type -> the name mlx-lm / mlx-vlm import.
MODEL_TYPE_REMAP: dict[str, str] = {
    "mistral": "llama",
    "llava": "mistral3",
    "phi-msft": "phixtral",
    "falcon_mamba": "mamba",
    "joyai_llm_flash": "deepseek_v3",
    "kimi_k2": "deepseek_v3",
    "qwen2_5_vl": "qwen2_vl",
    "minimax_m2": "minimax",
    "iquestcoder": "llama",
}

# Remapped model types that are vision-language models whatever their config says.
VISION_TYPES: tuple[str, ...] = (
    "qwen2_vl",
    "qwen3_vl",
    "qwen3_vl_moe",
    "mistral3",
    "pixtral",
)

# Architecture-name keywords (matched against the lower-cased architecture) that mark a vision model.
VISION_ARCH_KEYWORDS: tuple[str, ...] = (
    "vl",
    "vision",
    "omni",
    "florence",
    "pixtral",
)

# Diffusion model_types (image generation).
DIFFUSION_TYPES: tuple[str, ...] = (
    "flux",
    "sd3",
    "sdxl",
    "z_image",
    "stable-diffusion",
    "lance",
)

# Directory-name substrings that mark an image-generation model when the config says nothing more.
IMAGE_NAME_HINTS: tuple[str, ...] = ("image", "flux", "z-image")

# Gemma-4 assistant drafters: a model_type starting with the prefix and containing the marker loads as a VLM.
ASSISTANT_VLM_PREFIX = "gemma4"
ASSISTANT_VLM_MARKER = "assistant"

# Embedding model_type -> (module, class) of the engine that serves it; the module is imported when the engine is built.
EMBEDDING_ENGINES: dict[str, tuple[str, str]] = {
    "embedding_gemma2": ("gemma_embedding_engine", "GemmaEmbeddingEngine"),
}

TABLE: dict[str, Any] = {
    "MODEL_TYPE_REMAP": MODEL_TYPE_REMAP,
    "VISION_TYPES": VISION_TYPES,
    "VISION_ARCH_KEYWORDS": VISION_ARCH_KEYWORDS,
    "DIFFUSION_TYPES": DIFFUSION_TYPES,
    "IMAGE_NAME_HINTS": IMAGE_NAME_HINTS,
    "EMBEDDING_ENGINES": EMBEDDING_ENGINES,
}


def remap(model_type: str) -> str:
    """The name mlx-lm / mlx-vlm import for ``model_type`` (itself when it is not remapped)."""
    return MODEL_TYPE_REMAP.get(model_type, model_type)


def is_vision_type(remapped: str) -> bool:
    return remapped in VISION_TYPES


def is_vision_arch(arch: str) -> bool:
    return any(k in arch.lower() for k in VISION_ARCH_KEYWORDS)


def is_diffusion_type(model_type: str) -> bool:
    return model_type in DIFFUSION_TYPES


def is_image_name(name_lower: str) -> bool:
    return any(k in name_lower for k in IMAGE_NAME_HINTS)


def is_assistant_vlm(model_type: str) -> bool:
    return (
        model_type.startswith(ASSISTANT_VLM_PREFIX)
        and ASSISTANT_VLM_MARKER in model_type
    )


def embedding_engine(model_type: Any) -> tuple[str, str] | None:
    """(module, class) of the embedding engine for ``model_type``, or None (non-str values never match)."""
    if isinstance(model_type, str):
        return EMBEDDING_ENGINES.get(model_type)
    return None


def is_embedding(model_type: Any) -> bool:
    return embedding_engine(model_type) is not None
