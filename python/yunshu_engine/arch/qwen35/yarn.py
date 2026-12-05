"""Context extension by YaRN for the Qwen3.5 family, applied to the checkpoint config before the model is built.

Upstream's ``Qwen3_5RotaryEmbedding`` already builds the YaRN frequencies and the attention factor when a text config's
``rope_parameters`` say ``yarn`` (and turns the fused MRoPE kernel off, which ignores that factor). So ``YUNSHU_YARN_FACTOR``
is the same declaration the Hugging Face model card recommends for a longer window, written into the in-memory config:
every rotary module the model builds (target attention, MTP head) takes it, and no per-request switch exists. A
checkpoint that already declares ``yarn`` needs no setting; one that declares any other scaling is refused.

This is a quality option, not a lossless one: YaRN changes the position arithmetic at every length (Qwen documents a small
loss on short text), so the default stays 1 (native).
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterator
from typing import Any

logger = logging.getLogger(__name__)

# top-level model_type -> the text config upstream builds ``Qwen3_5RotaryEmbedding`` from
SUPPORTED = ("qwen3_5", "qwen3_5_moe")


def _declared(params: dict) -> str:
    return str(params.get("type") or params.get("rope_type") or "default")


def extend_config(config: dict, factor: float) -> dict | None:
    """Declare YaRN of ``factor`` in ``config`` in place; returns ``{factor, native, limit}`` or None when ``factor`` is 1.

    Raises ValueError for a non-finite / sub-1 factor, a family whose rotary upstream does not scale, or a checkpoint
    that already declares a rope scaling (extending it again would stack two scalings)."""
    if not math.isfinite(factor) or factor < 1:
        raise ValueError(f"YUNSHU_YARN_FACTOR must be finite and >= 1, got {factor!r}")
    if factor == 1:
        return None
    model_type = config.get("model_type")
    if model_type not in SUPPORTED:
        raise ValueError(
            f"YUNSHU_YARN_FACTOR={factor:g} is supported for {'/'.join(SUPPORTED)} only, not {model_type!r}"
        )
    text = config.get("text_config")
    if not isinstance(text, dict):
        raise ValueError("YUNSHU_YARN_FACTOR: the checkpoint config has no text_config")
    params = text.get("rope_parameters")
    native = text.get("max_position_embeddings")
    if not isinstance(params, dict) or not isinstance(native, int) or native <= 0:
        raise ValueError(
            "YUNSHU_YARN_FACTOR: the checkpoint declares no rope_parameters / max_position_embeddings to extend"
        )
    if _declared(params) != "default":
        raise ValueError(
            f"YUNSHU_YARN_FACTOR={factor:g}: the checkpoint already declares rope scaling "
            f"{_declared(params)!r} (factor {params.get('factor')}); unset the setting to serve it as declared"
        )
    text["rope_parameters"] = {
        **{k: v for k, v in params.items() if k not in ("type", "rope_type")},
        "type": "yarn",
        "rope_type": "yarn",
        "factor": float(factor),
        "original_max_position_embeddings": native,
    }
    text["max_position_embeddings"] = int(native * factor)
    logger.info(
        "YaRN declared: factor=%g native=%d window=%d (quality option; the MRoPE kernel is off, so the attention "
        "prologue runs upstream's cos/sin path)",
        factor,
        native,
        text["max_position_embeddings"],
    )
    return {
        "factor": float(factor),
        "native": native,
        "limit": text["max_position_embeddings"],
    }


def rotary_modules(model: Any) -> Iterator[Any]:
    """Every module of ``model`` that carries MRoPE state (target attention layers and the MTP head's)."""
    for _, module in model.named_modules():
        rope = getattr(module, "rotary_emb", None)
        if rope is not None and hasattr(rope, "attention_scaling"):
            yield rope


def check_loaded(model: Any, info: dict) -> int:
    """After the model is built: every rotary module runs the declared YaRN (frequency table != native, attention
    factor 1 + 0.1 ln factor, fused kernel off). Returns how many modules were checked; raises when none or a
    module kept the native rotary (a refused load beats a silently native long-context run)."""
    want = 1.0 + 0.1 * math.log(info["factor"])
    n = 0
    for rope in rotary_modules(model):
        n += 1
        if (
            getattr(rope, "fused_apply", True)
            or abs(float(rope.attention_scaling) - want) > 1e-6
        ):
            raise RuntimeError(
                "YUNSHU_YARN_FACTOR: a rotary module did not take the YaRN declaration "
                f"(fused_apply={getattr(rope, 'fused_apply', None)}, attention_scaling={rope.attention_scaling}, "
                f"expected {want:.6f}); the installed mlx-vlm may not scale this family's rope"
            )
    if n == 0:
        raise RuntimeError(
            "YUNSHU_YARN_FACTOR: the model has no MRoPE module to extend"
        )
    logger.info("YaRN engaged on %d rotary modules (factor %g)", n, info["factor"])
    return n
