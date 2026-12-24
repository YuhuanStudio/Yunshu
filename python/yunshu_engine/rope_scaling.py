# Upstream (MIT): derived from mlx-lm c99e51b "Apply rope_scaling in six model types" (ml-explore/mlx-lm #2187); tracked in vendor.json.
"""``rope_scaling`` on the text families whose mlx-vlm class builds a plain ``nn.RoPE``.

A text-only checkpoint loads through mlx-vlm's own text class of its family (``mlx_vlm.models.<type>``), not through mlx-lm, so the mlx-lm
fix (c99e51b, six model types) never reaches it. mlx-vlm 0.8.4 and its main (658fdab8) still build ``nn.RoPE(dims, traditional, base)`` for
stablelm, phi, starcoder2, gemma and cohere: a checkpoint that declares ``rope_scaling`` (linear / dynamic / llama3 / yarn) ran with
unscaled positions, silently wrong beyond its original window. mixtral already calls ``initialize_rope`` there and needs nothing.

``apply_rope_scaling`` is called once after the model is built (the rotary object has no weights): each ``nn.RoPE`` of an affected family is
replaced by ``initialize_rope`` with the dims, traditional flag and base it already had plus the checkpoint's ``rope_scaling``. A checkpoint
without ``rope_scaling`` (or with type ``default``) is untouched.
"""

from __future__ import annotations

import logging
import math
from typing import Any

import mlx.core as mx
import mlx.nn as nn

logger = logging.getLogger(__name__)

# model_type -> max_position_embeddings default of the mlx-lm class (the checkpoint's own value wins)
SCALED_ROPE_FAMILIES: dict[str, int] = {
    "stablelm": 4096,
    "phi": 2048,
    "starcoder2": 4096,
    "gemma": 8192,
    "cohere": 8192,
}


def _field(config: dict, key: str) -> Any:
    value = config.get(key)
    if value is None:
        value = (config.get("text_config") or {}).get(key)
    return value


def untruncate_yarn(model: Any, config: dict) -> int:
    """YaRN ``truncate: false`` (gpt-oss in transformers): the correction range is not rounded to
    whole dimensions. mlx-vlm's ``YarnRoPE`` always rounds, so its frequencies are computed again
    here with the formula of transformers' ``_compute_yarn_parameters``. The number replaced."""
    scaling = _field(config, "rope_scaling") or _field(config, "rope_parameters")
    if not isinstance(scaling, dict) or scaling.get("truncate", True):
        return 0
    from mlx_vlm.models.rope_utils import YarnRoPE

    base = scaling.get("rope_theta") or _field(config, "rope_theta") or 10000.0
    factor = scaling["factor"]
    original = scaling.get("original_max_position_embeddings", 4096)
    fast, slow = scaling.get("beta_fast") or 32, scaling.get("beta_slow") or 1
    replaced = 0
    for _name, module in model.named_modules():
        rope = getattr(module, "rope", None)
        if not isinstance(rope, YarnRoPE):
            continue
        dims = rope.dims

        def bound(rotations, dims=dims):
            turns = math.log(original / (rotations * 2 * math.pi))
            return dims * turns / (2 * math.log(base))

        low, high = max(bound(fast), 0), min(bound(slow), dims - 1)
        ramp = mx.clip(
            (mx.arange(dims // 2, dtype=mx.float32) - low)
            / (max(high, low + 0.001) - low),
            0,
            1,
        )
        extra = base ** (mx.arange(0, dims, 2, dtype=mx.float32) / dims)
        inter = factor * extra
        rope._freqs = (inter * extra) / (inter * (1 - ramp) + extra * ramp)
        mx.eval(rope._freqs)
        replaced += 1
    if replaced:
        logger.info("YaRN truncate=false applied to %d rotary embeddings", replaced)
    return replaced


def apply_rope_scaling(model: Any, config: dict) -> int:
    """Rebuild the rotary embeddings of ``model`` with the checkpoint's ``rope_scaling``; the number replaced."""
    model_type = _field(config, "model_type")
    default_window = SCALED_ROPE_FAMILIES.get(str(model_type))
    scaling = _field(config, "rope_scaling")
    if default_window is None or not isinstance(scaling, dict):
        return 0
    kind = scaling.get("type") or scaling.get("rope_type") or "default"
    if kind == "default":
        return 0
    from mlx_vlm.models.rope_utils import initialize_rope

    window = _field(config, "max_position_embeddings") or default_window
    replaced = 0
    for _name, module in model.named_modules():
        rope = getattr(module, "rope", None)
        if not isinstance(rope, nn.RoPE) or rope.scale != 1.0:
            continue
        # a module is a dict of its children: this instance only, the class and every other model are untouched
        module["rope"] = initialize_rope(
            rope.dims, rope.base, rope.traditional, scaling, window
        )
        replaced += 1
    if replaced:
        logger.info(
            "rope_scaling %s applied to %d rotary embeddings (%s)",
            kind,
            replaced,
            model_type,
        )
    return replaced
