"""A loadable random DFlash2 drafter directory for a target checkpoint (tests that need a real drafter load)."""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx


def write_dflash_drafter(target: Path, out: Path, layer_ids=None) -> Path:
    """A two-layer random DFlash2 drafter that fits ``target``: its drafts are noise, its paths are real."""
    from mlx.utils import tree_flatten
    from mlx_vlm.speculative.drafters.dflash2.config import DFlash2Config
    from mlx_vlm.speculative.drafters.dflash2.dflash2 import DFlash2DraftModel

    text = json.loads((target / "config.json").read_text())["text_config"]
    layers = text["num_hidden_layers"]
    # the released drafters' config.json shape: the backbone's fields plus a dflash_config block
    config = {
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3",
        "hidden_size": text["hidden_size"],
        "intermediate_size": 256,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 128,
        "vocab_size": text["vocab_size"],
        "max_position_embeddings": 4096,
        "layer_types": ["sliding_attention"] * 2,
        "sliding_window": 32,
        "num_target_layers": layers,
        "dflash_config": {
            "block_size": 8,
            "mask_token_id": 7,
            "target_layer_ids": layer_ids or [0, layers - 1],
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 8,
            "selector_top_k": 4,
        },
    }
    cfg = DFlash2Config.from_dict(config)
    model = DFlash2DraftModel(cfg)
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    out.mkdir(parents=True)
    (out / "config.json").write_text(json.dumps(config))
    mx.save_safetensors(
        str(out / "model.safetensors"), dict(tree_flatten(model.parameters()))
    )
    return out
