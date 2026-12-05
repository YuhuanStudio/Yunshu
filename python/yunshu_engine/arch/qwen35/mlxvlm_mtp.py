"""Checkpoint loaders the batch runner shares for Qwen3.5 / Qwen3.6 MTP heads: the tolerant target load, the MTP head tensors read from the
shards (or a separate ``mtp-weights.safetensors``) and the in-memory drafter. The standalone ``MLXVLMMtp`` round backend (a second MTP round
implementation with no serving dispatch) is deleted; MTP rounds run on the round driver (``mtp_lane.py``)."""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
from typing import cast

from yunshu_engine.mtp_checkpoint import standalone_mtp_map


@contextlib.contextmanager
def _tolerant_target_load():
    """Scoped: let the TARGET ignore the embedded mtp.* keys it doesn't use
    (they belong to the drafter). Restored immediately after — the drafter and
    everything else still load strictly. A target parameter without a tensor still fails."""
    from yunshu_engine.checkpoint_keys import lenient_extras_load

    with lenient_extras_load():
        yield


def _load_mtp_head_tensors(model_path: str, keep_prefix: bool = False) -> dict:
    """Read indexed MTP tensors without copying a drafter onto disk.

    ``keep_prefix`` keeps the HF ``mtp.`` names, which upstream ``sanitize`` needs
    (it stacks per-expert MoE tensors and shifts the zero-centred norms only then).
    """
    import mlx.core as mx
    from safetensors import safe_open

    index = json.loads((Path(model_path) / "model.safetensors.index.json").read_text())
    weight_map = index.get("weight_map", index)
    if not isinstance(weight_map, dict):
        raise ValueError("Invalid safetensors weight map")
    by_shard: dict[str, list[str]] = {}
    for key, shard in weight_map.items():
        if key.startswith("language_model.mtp.") or key.startswith("mtp."):
            by_shard.setdefault(shard, []).append(key)
    if not by_shard:  # a head shipped as mtp-weights*.safetensors beside the index
        for key, shard in standalone_mtp_map(model_path).items():
            if key.startswith("language_model.mtp.") or key.startswith("mtp."):
                by_shard.setdefault(shard, []).append(key)
    sel = {}
    for shard, keys in by_shard.items():
        path = Path(model_path) / shard
        try:
            # Match mlx-vlm's selective load where the safetensors dtype permits.
            with safe_open(path, framework="mlx") as source:
                tensors = {key: mx.array(source.get_tensor(key)) for key in keys}
        except (AttributeError, RuntimeError, TypeError):
            # safetensors' MLX bridge currently rejects bf16 in the Qwen3.8
            # head. Limit mx.load to its indexed shard, not every model shard.
            full_shard = mx.load(str(path))
            tensors = {key: cast(dict[str, mx.array], full_shard)[key] for key in keys}
        for key, value in tensors.items():
            name = (
                key.removeprefix("language_model.")
                if keep_prefix
                else key.removeprefix("language_model.mtp.").removeprefix("mtp.")
            )
            sel[name] = value
    if not sel:
        raise ValueError(f"No MTP tensors found in {model_path}")
    return sel


def tie_word_embeddings(src_cfg: dict) -> bool:
    """The target's ``tie_word_embeddings``: the text config's, else the top-level one (Qwen3.5-35B-A3B keeps it there only);
    a config that names neither raises (a drafter tied to the wrong head proposes from the wrong logits)."""
    text = src_cfg.get("text_config") or {}
    tie = text.get("tie_word_embeddings")
    if tie is None:
        tie = src_cfg.get("tie_word_embeddings")
    if tie is None:
        raise ValueError(
            "MTP head: config.json names no tie_word_embeddings (text_config or top level)"
        )
    return bool(tie)


def _load_drafter_in_memory(model_path: str):
    """Instantiate mlx-vlm's Qwen MTP head from the existing target shards."""
    import mlx.core as mx
    from mlx_vlm.speculative.drafters.qwen3_5_mtp.config import Qwen3_5MTPConfig
    from mlx_vlm.speculative.drafters.qwen3_5_mtp.qwen3_5_mtp import (
        Qwen3_5MTPDraftModel,
    )

    from yunshu_engine.head_loading import load_quantized_head

    src_cfg = json.loads((Path(model_path) / "config.json").read_text())
    text_cfg = src_cfg.get("text_config") or {}
    tie = tie_word_embeddings(src_cfg)
    config = Qwen3_5MTPConfig.from_dict(
        {
            "model_type": "qwen3_5_mtp",
            "text_config": text_cfg,
            "block_size": int(text_cfg.get("mtp_num_hidden_layers", 1)) + 2,
            "tie_word_embeddings": bool(tie),
        }
    )
    drafter = Qwen3_5MTPDraftModel(config)
    if int(text_cfg.get("num_experts", 0) or 0) > 0:
        # MoE head: HF per-expert tensors -> switch_mlp stacks (upstream sanitize).
        weights = drafter.sanitize(_load_mtp_head_tensors(model_path, keep_prefix=True))
    else:
        weights = _load_mtp_head_tensors(model_path)
    quant = src_cfg.get("mtplx_mtp_quantization") or src_cfg.get("quantization")
    if any(key.endswith(".scales") for key in weights) and not isinstance(quant, dict):
        raise ValueError("Quantized MTP head has no quantization config")

    def geometry(path, _module):
        if f"{path}.scales" not in weights:
            return False
        return {
            "group_size": int(quant["group_size"]),
            "bits": int(quant["bits"]),
            "mode": quant.get("mode", "affine"),
        }

    load_quantized_head(drafter, weights, geometry, "Qwen MTP head")
    mx.eval(drafter.parameters())
    return drafter
