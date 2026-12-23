"""``mlx_vlm.models.fish_thinker``: mlx-vlm's Qwen3.5-MoE language model plus the causal audio encoder.

The weights are the converter's layout (``scripts/convert_fish_omni.py``): the zero-centred norms are already
shifted, so ``sanitize`` changes nothing and only leaves the MTP head to the drafter loader.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_vlm.models.base import BaseModelConfig, InputEmbeddingsFeatures
from mlx_vlm.models.qwen3_5_moe.config import TextConfig  # noqa: F401
from mlx_vlm.models.qwen3_5_moe.language import LanguageModel

from ...turn_detect.audio_encoder import AudioEncoder
from .audio_layout import BLOCK_FRAMES, frame_token_count


@dataclass
class AudioConfig(BaseModelConfig):
    d_model: int = 1280
    encoder_attention_heads: int = 20
    encoder_ffn_dim: int = 5120
    encoder_layers: int = 32
    downsample_hidden_size: int = 480
    output_dim: int = 2048


@dataclass
class VisionConfig(BaseModelConfig):
    """No vision tower; the text model's position code reads the merge size."""

    spatial_merge_size: int = 2


@dataclass
class ModelConfig(BaseModelConfig):
    text_config: TextConfig
    audio_config: AudioConfig
    vision_config: VisionConfig
    model_type: str = "fish_thinker"
    audio_token_id: int = 248076
    image_token_id: int = 248056
    video_token_id: int = 248057
    vision_start_token_id: int = 248053
    eos_token_id: int = 248046
    vocab_size: int = 252288

    @classmethod
    def from_dict(cls, params):
        nested = {
            "text_config": TextConfig,
            "audio_config": AudioConfig,
            "vision_config": VisionConfig,
        }
        known = inspect.signature(cls).parameters
        values = {k: v for k, v in params.items() if k in known}
        for name, config in nested.items():
            value = values.get(name) or {}
            values[name] = config.from_dict(value) if isinstance(value, dict) else value
        return cls(**values)


def encode_clips(encoder, input_features: mx.array, mask: mx.array) -> mx.array:
    """``[tokens, output_dim]`` of every clip in order. Each clip is encoded by itself. As Fish does: a last
    partial block behind full ones is zero-padded to a whole one (the slots past the clip are cut off; the
    encoder attends to the past only), a clip under one block is not padded."""
    out = []
    for clip in range(input_features.shape[0]):
        frames = int(np.array(mask[clip]).sum())
        mel = input_features[clip, :, :frames]
        short = -frames % BLOCK_FRAMES
        if short and frames > BLOCK_FRAMES:
            mel = mx.pad(mel, [(0, 0), (0, short)])
        out.append(encoder(mel)[0, : frame_token_count(frames)])
    return mx.concatenate(out)


class Model(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        audio = config.audio_config
        self.audio_encoder = AudioEncoder(
            width=audio.d_model,
            heads=audio.encoder_attention_heads,
            ffn=audio.encoder_ffn_dim,
            layers=audio.encoder_layers,
            channels=audio.downsample_hidden_size,
            output_dim=audio.output_dim,
        )
        self.language_model = LanguageModel(config.text_config, config)

    def get_input_embeddings(
        self, input_ids=None, pixel_values=None, input_features=None, **kwargs
    ):
        if pixel_values is not None:
            raise ValueError("this model takes audio and text, not images")
        embeds = self.language_model.model.embed_tokens(input_ids)
        # one position per token; the served path takes a media prompt's mRoPE triple (time, height, width)
        position_ids = mx.broadcast_to(
            mx.arange(input_ids.shape[1], dtype=mx.int32)[None, None, :],
            (3, *input_ids.shape),
        )
        rope_deltas = mx.zeros((input_ids.shape[0], 1), dtype=mx.int32)
        if input_features is not None:
            audio = encode_clips(
                self.audio_encoder, input_features, kwargs["feature_attention_mask"]
            )
            slots = np.flatnonzero(
                np.array(input_ids).reshape(-1) == self.config.audio_token_id
            )
            if len(slots) != audio.shape[0]:
                raise ValueError(
                    f"{len(slots)} audio slots for {audio.shape[0]} audio features"
                )
            flat = embeds.reshape(-1, embeds.shape[-1])
            flat[mx.array(slots.astype(np.uint32))] = audio.astype(flat.dtype)
            embeds = flat.reshape(embeds.shape)
        return InputEmbeddingsFeatures(
            inputs_embeds=embeds, position_ids=position_ids, rope_deltas=rope_deltas
        )

    def __call__(self, input_ids, pixel_values=None, mask=None, cache=None, **kwargs):
        if kwargs.get("inputs_embeds") is None:
            features = self.get_input_embeddings(
                input_ids, pixel_values, mask=mask, **kwargs
            )
            kwargs.update(features.to_dict())
        for name in ("input_features", "feature_attention_mask"):
            kwargs.pop(name, None)
        return self.language_model(input_ids, mask=mask, cache=cache, **kwargs)

    def sanitize(self, weights):
        return {k: v for k, v in weights.items() if not k.startswith("mtp.")}

    @property
    def quant_predicate(self):
        return self.language_model.quant_predicate
