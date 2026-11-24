"""Z-Image checkpoint loading: safetensors keys to module parameters, dequantize / requantize."""

from __future__ import annotations

import glob
import logging
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn

logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════════════════════
# Weight loading — maps safetensors keys to our nn.Module structure
# ═══════════════════════════════════════════════════════════════════════════════


def load_component_weights(model_path: Path, subdir: str) -> dict:
    """Load all safetensors from a subdirectory into a flat dict."""
    weights: dict[str, Any] = {}
    for f in sorted(glob.glob(str(model_path / subdir / "*.safetensors"))):
        weights.update(mx.load(f))
    return weights


def dequantize_weights(
    pairs: list[tuple[str, mx.array]],
    group_size: int = 64,
    bits: int = 4,
    keep_quantized: set[str] | None = None,
) -> list[tuple[str, mx.array]]:
    """Dequantize quantized weight triplets (weight+scales+biases) to float16.

    ``keep_quantized`` holds module paths whose triplet passes through untouched (the module is a
    QuantizedLinear and loads weight / scales / biases as they are).

    Takes a list of (key, value) pairs. For any .weight key that is uint32
    (quantized), finds the corresponding .scales and .biases, dequantizes,
    and returns only float16 weights (drops .scales/.biases keys).
    """
    # Index by key for fast lookup
    by_key = {}
    for k, v in pairs:
        by_key[k] = v

    keep = keep_quantized or set()
    result = []
    processed = set()
    for k, v in pairs:
        if k in processed:
            continue
        if k.endswith((".scales", ".biases")):
            if k.rsplit(".", 1)[0] in keep:
                result.append((k, v))
            processed.add(k)
            continue
        if (
            k.endswith(".weight")
            and v.dtype == mx.uint32
            and k[: -len(".weight")] not in keep
        ):
            # Found quantized weight — dequantize
            prefix = k[: -len(".weight")]
            scales = by_key.get(f"{prefix}.scales")
            biases = by_key.get(f"{prefix}.biases")
            if scales is not None:
                deq = mx.dequantize(v, scales, biases, group_size, bits)
                bias_key = f"{prefix}.bias"
                bias_val = by_key.get(bias_key)
                result.append((k, deq.astype(mx.float16)))
                if bias_val is not None:
                    result.append((bias_key, bias_val))
                processed.add(k)
                processed.add(f"{prefix}.scales")
                processed.add(f"{prefix}.biases")
                if bias_val is not None:
                    processed.add(bias_key)
                continue
        # Regular (non-quantized) weight — pass through
        result.append((k, v))

    return result


def load_weights_into(
    model: nn.Module, weight_pairs: list[tuple[str, mx.array]]
) -> None:
    """Load weight pairs into a model by building nested dict and calling update().

    Works around MLX tree_unflatten recursion limit for large models.
    """
    tree = build_nested_dict(weight_pairs)
    model.update(tree, strict=False)
    mx.eval(model.parameters())


def build_nested_dict(pairs: list[tuple[str, mx.array]]) -> dict:
    """Build a nested dict from flat (key, value) pairs.

    Handles list-indexed keys (e.g., "layers.0." → list[0]).
    """
    root: dict = {}
    for key, val in pairs:
        parts = key.split(".")
        d = root
        for _i, part in enumerate(parts[:-1]):
            next_d = d.get(part)
            if next_d is None:
                next_d = {}
                d[part] = next_d
            d = next_d
        d[parts[-1]] = val

    # Convert dict-indexed lists to actual lists
    convert_to_lists(root)
    return root


def convert_to_lists(d: dict) -> None:
    """Recursively convert dict keys that are all numeric strings to lists."""
    for key, val in list(d.items()):
        if isinstance(val, dict):
            # Check if all keys are numeric (list indices)
            if val and all(k.isdigit() for k in val):
                indices = sorted((int(k), k) for k in val)
                lst = [None] * (indices[-1][0] + 1)
                for idx, str_idx in indices:
                    item = val[str_idx]
                    if isinstance(item, dict):
                        convert_to_lists(item)
                    lst[idx] = item
                d[key] = lst
            else:
                convert_to_lists(val)


def remap_text_encoder_weights(raw: dict) -> list[tuple[str, mx.array]]:
    """Remap text encoder weights: 'model.X' → 'X'."""
    pairs = []
    for key, val in raw.items():
        new_key = key
        if key.startswith("model."):
            new_key = key[len("model.") :]
        pairs.append((new_key, val))
    return pairs


def remap_transformer_weights(raw: dict) -> list[tuple[str, mx.array]]:
    """Remap transformer weights.

    Key differences from safetensors → our model:
    - t_embedder.mlp.{0,2} → t_embedder.linear{1,2}
    - cap_embedder.{0,1} stays same
    - all_final_layer.2-1.adaLN_modulation.{1 → 0} (index shift)
    - all_x_embedder.2-1.* → all_x_embedder.*
    - all_final_layer.2-1.* → all_final_layer.*
    - x_pad_token / cap_pad_token — skipped (handled separately)
    """
    pairs = []
    for key, val in raw.items():
        # Skip pad tokens — handled separately after load
        if key.startswith("x_pad_token") or key.startswith("cap_pad_token"):
            continue
        new_key = key
        # Timestep embedder: mlp indices → linear indices
        if key.startswith("t_embedder.mlp.0."):
            new_key = key.replace("t_embedder.mlp.0.", "t_embedder.linear1.")
        elif key.startswith("t_embedder.mlp.2."):
            new_key = key.replace("t_embedder.mlp.2.", "t_embedder.linear2.")
        # Cap embedder: list indices → named modules
        elif key.startswith("cap_embedder.0."):
            new_key = key.replace("cap_embedder.0.", "cap_embedder.norm.")
        elif key.startswith("cap_embedder.1."):
            new_key = key.replace("cap_embedder.1.", "cap_embedder.proj.")
        # Flatten to_out.0.* → to_out.*
        elif ".to_out.0." in key:
            new_key = key.replace(".to_out.0.", ".to_out.")
        # Flatten adaLN_modulation.0.* → adaLN_modulation.*
        elif ".adaLN_modulation.0." in key:
            new_key = key.replace(".adaLN_modulation.0.", ".adaLN_modulation.")
        # Flatten all_x_embedder.2-1.* → all_x_embedder.*
        elif key.startswith("all_x_embedder.2-1."):
            new_key = key.replace("all_x_embedder.2-1.", "all_x_embedder.")
        # Flatten all_final_layer.2-1.* → all_final_layer.*
        elif key.startswith("all_final_layer.2-1."):
            new_key = key.replace("all_final_layer.2-1.", "all_final_layer.")
            # adaLN index .1. → flatten (model has flat nn.Linear, not list)
            if ".adaLN_modulation.1." in new_key:
                new_key = new_key.replace(".adaLN_modulation.1.", ".adaLN_modulation.")
        pairs.append((new_key, val))
    return pairs


def remap_vae_weights(
    raw: dict, component: str = "decoder"
) -> list[tuple[str, mx.array]]:
    """Remap VAE weights for decoder or encoder.

    VAE safetensors weights are in PyTorch OIHW format: (out, in, kH, kW)
    MLX Conv2d expects OHWI format: (out, kH, kW, in)
    So conv weights need transpose: (0, 2, 3, 1)
    """
    result = []
    prefix = f"{component}."
    for key, val in raw.items():
        if not key.startswith(prefix):
            continue
        local_key = key[len(prefix) :]
        # Flatten to_out.0.* → to_out.*
        if ".to_out.0." in local_key:
            local_key = local_key.replace(".to_out.0.", ".to_out.")
        # Transpose conv weights from OIHW → OHWI (MLX format)
        is_conv_weight = (
            local_key.endswith(".weight")
            and val.ndim == 4
            and (
                ".conv" in local_key
                or local_key.startswith("conv_")
                or local_key.startswith("conv.")
                or "/conv" in local_key
            )
        )
        if is_conv_weight:
            val = val.transpose(0, 2, 3, 1)
        result.append((local_key, val))

    return result


def quantize_model(model, quant_config: dict, weight_keys: set[str] | None = None):
    """Apply 4-bit quantization to compatible layers.

    Only quantizes layers that have corresponding .scales keys in the weight file.
    """
    group_size = quant_config.get("group_size", 64)
    bits = quant_config.get("bits", 4)

    def predicate(path, module):
        if not hasattr(module, "to_quantized"):
            return False
        # Skip norm layers and embeddings
        if isinstance(module, (nn.RMSNorm, nn.LayerNorm, nn.Embedding)):
            return False
        # Skip if weight size not divisible by group_size
        if hasattr(module, "weight") and module.weight.size % group_size != 0:
            return False
        # Only quantize if .scales exists for this key in the weight file
        if weight_keys is not None:
            return f"{path}.scales" in weight_keys
        return True

    nn.quantize(model, group_size=group_size, bits=bits, class_predicate=predicate)


# ═══════════════════════════════════════════════════════════════════════════════
# Scheduler — Linear flow-matching with mu-shift
# ═══════════════════════════════════════════════════════════════════════════════
