"""Encoded audio kept by content in the same ``FeatureStore`` as images, so a turn encodes only its new clips.

One entry is a clip's rows of ``inputs_embeds`` (what the audio tower and projector make of it). They are read off
``get_input_embeddings`` run on the clip alone, between the two tokens that enclose it; the full prompt then goes
through without audio and the stored rows are put at its audio placeholders. No model class is touched. Whether a
model's inputs come out the same that way is measured at load (``BatchRunner._audio_cache_scope``).
"""

from __future__ import annotations

from typing import Any

from .media_keys import spans_of

# processor outputs with one row per clip (the audio tower's own inputs)
PER_CLIP = (
    "input_features",
    "input_features_mask",
    "feature_attention_mask",
    "audio_feature_lengths",
)


def clip_data(data: dict, clip: int, clips: int, start: int, stop: int, length: int):
    """``data`` as a one-clip prompt of positions ``[start, stop)``: that clip's own rows, those positions of what
    runs along the prompt, the rest as it is."""
    out = {}
    for name, value in data.items():
        shape: tuple = getattr(value, "shape", ())
        if name in PER_CLIP and shape and shape[0] == clips:
            value = value[clip : clip + 1]
        elif len(shape) >= 2 and shape[1] == length:
            value = value[:, start:stop]
        out[name] = value
    return out


def embed(
    model: Any,
    input_ids: Any,
    mask: Any,
    data: dict,
    media_ids: set[int],
    store: Any,
    keys: list,
):
    """``get_input_embeddings`` of an audio-only prompt with each clip's rows taken from ``store`` (encoded and
    stored when new); ``keys`` name the clips. None when the placeholders do not line up with the clips."""
    import mlx.core as mx
    import numpy as np

    ids = input_ids[0].tolist()
    spans = spans_of(ids, media_ids)
    if len(spans) != len(keys):
        return None
    length = len(ids)
    rows = []
    for clip, ((start, end), key) in enumerate(zip(spans, keys, strict=True)):
        found = store.get((*key, end - start), "audio")
        if found is None:
            first, stop = max(start - 1, 0), min(end + 1, length)
            alone = model.get_input_embeddings(
                input_ids[:, first:stop],
                None,
                mask=None if mask is None else mask[:, first:stop],
                **clip_data(data, clip, len(keys), first, stop, length),
            )
            found = alone.inputs_embeds[0, start - first : end - first]
            mx.eval(found)
            store.put((*key, end - start), found)
        rows.append(found)
    text = {k: v for k, v in data.items() if k not in PER_CLIP}
    out = model.get_input_embeddings(input_ids, None, mask=mask, **text)
    slots = np.concatenate([np.arange(a, b) for a, b in spans]).astype(np.uint32)
    embeds = out.inputs_embeds
    flat = embeds.reshape(-1, embeds.shape[-1])
    flat[mx.array(slots)] = mx.concatenate(rows).astype(flat.dtype)
    out.inputs_embeds = flat.reshape(embeds.shape)
    return out
