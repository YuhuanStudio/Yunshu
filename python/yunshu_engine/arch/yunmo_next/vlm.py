"""The mlx-vlm model contract around the Yunmo-Next MLX port (``model.py``).

Yunshu loads every model through mlx-vlm (``engine_load``: ``mlx_vlm.models.<model_type>`` with ``ModelConfig`` and
``Model``, the model exposing ``language_model``). The port was written against mlx-lm's contract; this module wraps it
without changing its arithmetic, and ``install_mlx_vlm_model`` registers it as ``mlx_vlm.models.yunmo_next``.
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx_vlm.models.base import InputEmbeddingsFeatures, LanguageModelOutput

from .model import Model as _TextModel
from .model import ModelArgs


class ModelConfig(ModelArgs):
    """The port's own arguments; ``from_dict`` keeps only its fields (mlx-vlm adds text/vision/audio config keys)."""


class LanguageModel(_TextModel):
    """The port's model returning mlx-vlm's ``LanguageModelOutput``."""

    def __call__(  # type: ignore[override]
        self,
        inputs: mx.array,
        cache: list | None = None,
        inputs_embeds: mx.array | None = None,
        mask: Any = None,
        **kwargs: Any,
    ) -> LanguageModelOutput:
        return LanguageModelOutput(
            logits=super().__call__(inputs, cache, inputs_embeds)
        )

    def make_cache(self) -> list:
        # mlx-vlm's cache classes everywhere: the prefix cache (APC) clones and restores those exactly
        from mlx_vlm.models.cache import ArraysCache, KVCache, RotatingKVCache

        out: list = []
        for i in range(self.args.num_hidden_layers):
            if not self.args.is_attention_layer(i):
                out.append(ArraysCache(size=2))
            elif self.args.is_global_layer(i):
                out.append(KVCache())
            else:
                out.append(RotatingKVCache(max_size=self.args.attention_window))
        return out


class Model(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.model_type = config.model_type
        self.language_model = LanguageModel(config)

    def get_input_embeddings(
        self,
        input_ids: mx.array | None = None,
        pixel_values: mx.array | None = None,
        **kwargs: Any,
    ) -> InputEmbeddingsFeatures:
        return InputEmbeddingsFeatures(
            inputs_embeds=self.language_model.model.embed_tokens(input_ids)
        )

    def __call__(
        self,
        input_ids: mx.array,
        pixel_values: mx.array | None = None,
        mask: Any = None,
        cache: list | None = None,
        **kwargs: Any,
    ) -> LanguageModelOutput:
        return self.language_model(input_ids, cache=cache, **kwargs)

    def sanitize(self, weights: dict) -> dict:
        weights = self.language_model.sanitize(
            {k.removeprefix("language_model."): v for k, v in weights.items()}
        )
        return {f"language_model.{k}": v for k, v in weights.items()}

    @property
    def layers(self) -> list:
        return self.language_model.layers

    def make_cache(self) -> list:
        return self.language_model.make_cache()
