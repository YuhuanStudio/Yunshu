"""Load a converted Fish ATD checkpoint for a single MLX execution thread."""

import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from .audio_encoder import AudioEncoder
from .backbone import TurnBackbone


class AtdWeights(nn.Module):
    def __init__(self, config: dict, token_count: int):
        super().__init__()
        audio = config["audio_encoder_config"]
        self.audio_encoder = AudioEncoder(
            width=audio["d_model"],
            heads=audio["encoder_attention_heads"],
            ffn=audio["encoder_ffn_dim"],
            layers=audio["encoder_layers"],
            channels=audio["downsample_hidden_size"],
            output_dim=audio["output_dim"],
        )
        self.language_model = TurnBackbone.create_model(config, token_count)


def load_checkpoint(path: str | Path) -> tuple[AtdWeights, dict]:
    path = Path(path)
    metadata = json.loads((path / "yunshu_atd.json").read_text())
    model = AtdWeights(metadata["source_config"], len(metadata["token_ids"]))
    bits = metadata["bits"]
    if bits:
        nn.quantize(
            model,
            group_size=metadata["group_size"],
            bits=bits,
            class_predicate=lambda name, module: (
                name.startswith("language_model.") and isinstance(module, nn.Linear)
            ),
        )
    index = json.loads((path / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    weights: dict[str, mx.array] = {}
    for filename in sorted(set(index.values())):
        shard = mx.load(str(path / filename))
        if not isinstance(shard, dict):
            raise ValueError(f"invalid tensor shard: {filename}")
        expected = {key for key, value in index.items() if value == filename}
        if set(shard) != expected:
            raise ValueError(f"tensor index mismatch in {filename}")
        weights.update(shard)
    model.load_weights(list(weights.items()), strict=True)
    return model, metadata
