"""Placeholder token ids of a model's media (image / video / audio): the ids a prompt's media spans are made of."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

# The names these ids travel under (mlx_vlm.apc reads the ``*_index`` spellings, a processor the
# ``*_token_id`` ones; a family may declare either, or neither).
_KEYS = (
    "image_token_id",
    "image_token_index",
    "video_token_id",
    "video_token_index",
    "audio_token_id",
    "audio_token_index",
)


def _from(source) -> set[int]:
    ids: set[int] = set()
    for key in _KEYS:
        token = getattr(source, key, None) if source is not None else None
        if token is not None:
            ids.add(int(token))
    return ids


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
        ids.update(_from(config))
    return ids


def carry_placeholder_ids(model, processor) -> set[int]:
    """Put the processor's placeholder ids on the model's config where the config class does not declare them.

    The processor is the object that inserts the placeholders into a prompt, so its ids are the ones a media span is
    made of — and every consumer of them reads the config (``mlx_vlm.apc.multimodal_token_ids_from_config``, our
    APC media safety, the media probe). A family whose config dataclass drops fields its own checkpoint carries
    (MiniCPM-V 4.6 declares no ``image_token_id`` / ``video_token_id``, upstream ``minicpmv4_6/config.py``) would
    otherwise look media-free: no span keying, and a checkpoint allowed to end inside an image. Returns the ids
    carried, so a caller can log what it filled.
    """
    config = getattr(model, "config", None)
    if config is None or processor is None:
        return set()
    carried: set[int] = set()
    filled: list[str] = []
    for key in _KEYS:
        token = getattr(processor, key, None)
        if token is not None and getattr(config, key, None) is None:
            setattr(config, key, int(token))
            carried.add(int(token))
            filled.append(f"{key}={int(token)}")
    if carried:
        logger.warning(
            "media placeholders: the model's config left these undeclared, carried what the processor uses: %s",
            ", ".join(filled),
        )
    return carried
