"""Placeholder token ids of a model's media (image / video / audio): the ids a prompt's media spans are made of."""

from __future__ import annotations


def media_token_ids(model) -> set[int]:
    """Media IDs can live on the VLM wrapper, not its text-only backbone."""
    from mlx_vlm.apc import multimodal_token_ids_from_config

    configs = [
        getattr(model, "config", None),
        getattr(getattr(model, "language_model", None), "config", None),
    ]
    ids: set[int] = set()
    for config in list(configs):
        configs.extend(
            getattr(config, key, None) for key in ("thinker_config", "text_config")
        )
    for config in configs:
        if config is None:
            continue
        ids.update(multimodal_token_ids_from_config(config))
        for key in ("audio_token_id", "audio_token_index"):
            token = getattr(config, key, None)
            if token is not None:
                ids.add(int(token))
    return ids
