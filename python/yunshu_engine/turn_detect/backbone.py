"""Qwen3.5 ATD backbone step with per-session attention and GDN cache."""

from typing import cast

import mlx.core as mx
from mlx_vlm.models.qwen3_5.config import TextConfig
from mlx_vlm.models.qwen3_5.language import LanguageModel


class TurnBackbone:
    """Drive an already-loaded, vocabulary-pruned tied-embedding backbone."""

    def __init__(self, model: LanguageModel, config: dict, token_ids: list[int]):
        self.model = model
        self.td = config["turn_detection"]
        self.rows = {token: index for index, token in enumerate(token_ids)}
        self.reset(self.td["turn_token_ids"][0])

    @staticmethod
    def create_model(config: dict, token_count: int) -> LanguageModel:
        text = dict(config["text_config"])
        text["model_type"] = "qwen3_5_text"
        text["vocab_size"] = token_count
        text["tie_word_embeddings"] = True
        rope = dict(text["rope_parameters"])
        rope.setdefault("mrope_section", [11, 11, 10])
        text["rope_parameters"] = rope
        return LanguageModel(TextConfig.from_dict(text))

    def reset(self, prefix_id: int) -> None:
        self.cache = self.model.make_cache()
        self.next_id = prefix_id

    def step(self, audio_features: mx.array, playing: bool) -> mx.array:
        if audio_features.shape != (1, 4, self.model.args.hidden_size):
            raise ValueError("expected four audio embeddings")
        td = self.td
        ids = [
            self.next_id,
            td["audio_start_token_id"],
            *([td["audio_pad_token_id"]] * 4),
            td["audio_end_token_id"],
            td["state_token_ids"]["playing" if playing else "idle"],
        ]
        input_ids = mx.array([[self.rows[token] for token in ids]])
        embeds = self.model.model.embed_tokens(input_ids)
        embeds = mx.concatenate([embeds[:, :2], audio_features, embeds[:, 6:]], axis=1)
        hidden = self.model.model(input_ids, inputs_embeds=embeds, cache=self.cache)
        logits = self.model.model.embed_tokens.as_linear(hidden[:, -1:, :])
        self.next_id = td["turn_slot_token_id"]
        return cast(
            mx.array,
            logits[0, 0, mx.array([self.rows[t] for t in td["turn_token_ids"]])],
        )
