"""``mlx_vlm.models.minicpmo5_5``: mlx-vlm's MiniCPM-V 4.7 (Qwen3.5-MoE text, canvas positions) plus the audio encoder.

Text weights arrive in the converter's layout (zero-centred norms already shifted, experts split); vision, audio and projector
keep the names of the release and are mapped here. The speech head (``tts.*``) is not part of the text model.
"""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_vlm.models.base import InputEmbeddingsFeatures
from mlx_vlm.models.minicpmo.audio import AudioModel, AudioProjector
from mlx_vlm.models.minicpmo.config import AudioConfig
from mlx_vlm.models.minicpmv4_6.config import VisionConfig  # noqa: F401
from mlx_vlm.models.minicpmv4_7.config import ModelConfig as MiniCPMVConfig
from mlx_vlm.models.minicpmv4_7.config import TextConfig  # noqa: F401
from mlx_vlm.models.minicpmv4_7.minicpmv4_7 import Model as MiniCPMVModel

from .audio_layout import CHUNK_STEPS, PIECE_FRAMES, POOL

RENAMED = (
    ("vpm.vit_merger.", "vit_merger."),
    ("vpm.", "vision_tower."),
    ("resampler.", "merger."),
    ("apm.", "audio_tower."),
)
KEPT = (
    "language_model.",
    "vision_tower.",
    "vit_merger.",
    "merger.",
    "audio_tower.",
    "audio_projection_layer.",
)


@dataclass
class ModelConfig(MiniCPMVConfig):
    model_type: str = "minicpmo5_5"
    audio_config: AudioConfig | None = None
    audio_token_id: int | None = None

    @classmethod
    def from_dict(cls, params):
        text = params.get("text_config") or {}
        kinds, every = text.get("layer_types"), text.get("full_attention_interval", 4)
        if kinds and kinds != [
            "linear_attention" if (i + 1) % every else "full_attention"
            for i in range(len(kinds))
        ]:
            raise ValueError(
                "minicpmo5_5: this order of attention layers is not supported"
            )
        config = super().from_dict(params)
        audio = params.get("audio_config") or {}
        config.audio_config = (
            AudioConfig.from_dict(audio) if isinstance(audio, dict) else audio
        )
        config.audio_token_id = params.get("audio_token_id")
        return config


class ChunkedAudioModel(AudioModel):
    """The Whisper encoder as MiniCPM-o 5.5 runs it: a step sees its own second and what came before, never the future."""

    def __call__(self, mel: mx.array) -> mx.array:  # [mels, frames] -> [steps, width]
        x = mel.T[None].astype(self.conv1.weight.dtype)
        x = nn.gelu(self.conv2(nn.gelu(self.conv1(x))))
        steps = x.shape[1]
        x = x + self.embed_positions.weight[:steps]
        at = mx.arange(steps)
        mask = at[None, :] < (at[:, None] // CHUNK_STEPS + 1) * CHUNK_STEPS
        for layer in self.layers:
            attn, y = layer.self_attn, layer.self_attn_layer_norm(x)
            q, k, v = (
                p(y).reshape(1, steps, attn.num_heads, -1).transpose(0, 2, 1, 3)
                for p in (attn.q_proj, attn.k_proj, attn.v_proj)
            )
            y = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=attn.scale, mask=mask
            )
            x = x + attn.out_proj(y.transpose(0, 2, 1, 3).reshape(1, steps, -1))
            y = layer.final_layer_norm(x)
            x = x + layer.fc2(nn.gelu(layer.fc1(y)))
        states: mx.array = self.layer_norm(x)[0]
        return states

    def stream(self, mel, cache, left=0, right=1):
        """One second, with convolution overlap but without future attention.

        The streaming mel carries two frames on either side. Encoder positions and
        attention keys advance by the 50 real frames only; the overlap is never
        inserted twice. The caller starts a fresh encoder cache every 30 seconds.
        """
        x = mel.transpose(0, 2, 1).astype(self.conv1.weight.dtype)
        x = nn.gelu(self.conv2(nn.gelu(self.conv1(x))))
        x = x[:, left : x.shape[1] - right if right else None]
        offset = cache[0].offset
        x = x + self.embed_positions.weight[offset : offset + x.shape[1]]
        for layer, past in zip(self.layers, cache, strict=True):
            attn, y = layer.self_attn, layer.self_attn_layer_norm(x)
            q, k, v = (
                p(y).reshape(1, x.shape[1], attn.num_heads, -1).transpose(0, 2, 1, 3)
                for p in (attn.q_proj, attn.k_proj, attn.v_proj)
            )
            k, v = past.update_and_fetch(k, v)
            y = mx.fast.scaled_dot_product_attention(q, k, v, scale=attn.scale)
            x = x + attn.out_proj(y.transpose(0, 2, 1, 3).reshape(x.shape))
            y = layer.final_layer_norm(x)
            x = x + layer.fc2(nn.gelu(layer.fc1(y)))
        return self.layer_norm(x)


class Model(MiniCPMVModel):
    def __init__(self, config: ModelConfig):
        super().__init__(config)
        audio = config.audio_config
        if audio is None:
            raise ValueError("minicpmo5_5: the config has no audio_config")
        self.audio_tower = ChunkedAudioModel(audio)
        self.audio_projection_layer = AudioProjector(
            audio.encoder_ffn_dim // 4, config.text_config.hidden_size
        )

    def encode_clip(self, mel: mx.array) -> mx.array:
        """``[tokens, hidden]`` of one clip; each 30 s piece is encoded by itself."""
        out = []
        for at in range(0, mel.shape[1], PIECE_FRAMES):
            states = self.audio_projection_layer(
                self.audio_tower(mel[:, at : at + PIECE_FRAMES])
            )
            n = states.shape[0] // POOL
            if n:
                out.append(states[: n * POOL].reshape(n, POOL, -1).mean(axis=1))
        return mx.concatenate(out)

    def get_input_embeddings(
        self, input_ids=None, pixel_values=None, input_features=None, **kwargs
    ):
        frames = kwargs.pop("feature_attention_mask", None)
        found = super().get_input_embeddings(input_ids, pixel_values, **kwargs)
        if input_features is None:
            return found
        clips = mx.concatenate(
            [
                self.encode_clip(input_features[i, :, : int(frames[i].sum().item())])
                for i in range(input_features.shape[0])
            ]
        )
        slots = np.flatnonzero(
            np.array(input_ids).reshape(-1) == self.config.audio_token_id
        )
        if len(slots) != clips.shape[0]:
            raise ValueError(
                f"{len(slots)} audio slots for {clips.shape[0]} audio features"
            )
        embeds = found.inputs_embeds
        flat = embeds.reshape(-1, embeds.shape[-1])
        flat[mx.array(slots.astype(np.uint32))] = clips.astype(flat.dtype)
        return InputEmbeddingsFeatures(
            inputs_embeds=flat.reshape(embeds.shape),
            position_ids=found.position_ids,
            rope_deltas=found.rope_deltas,
        )

    def sanitize(self, weights):
        out = {}
        for key, value in weights.items():
            for old, new in RENAMED:
                if key.startswith(old):
                    key = new + key[len(old) :]
                    break
            if not key.startswith(KEPT):
                continue
            if (
                key.endswith("embeddings.patch_embedding.weight")
                and value.shape[-1] != 3
            ):
                value = value.transpose(0, 2, 3, 1)
            if (
                key.startswith("audio_tower.conv")
                and key.endswith(".weight")
                and value.shape[1] != 3
            ):
                value = value.transpose(0, 2, 1)
            out[key] = value
        return out
