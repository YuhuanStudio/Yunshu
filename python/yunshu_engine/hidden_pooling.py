"""Pooled sentence vectors from a causal-LM / VLM's own hidden states.

The fallback behind ``/v1/embeddings`` and ``/v1/pooling`` when the served checkpoint is not a dedicated
embedder: run the text backbone (not the LM head, whose vocabulary-space logits make a meaningless
embedding), then pool over the sequence. Synchronous MLX work: the caller runs it on the MLX executor.
"""

from __future__ import annotations

import logging
from typing import Any

import mlx.core as mx

logger = logging.getLogger(__name__)

POOLING_TYPES = ("CLS", "MEAN", "LAST")


def resolve_backbone(model: Any) -> Any | None:
    """The module that maps token ids to hidden states.

    mlx-vlm wraps the text model in ``language_model`` (which applies the LM head), its inner ``.model``
    is the backbone; mlx-lm models expose ``model`` / ``body`` / ``transformer`` / ``backbone``.
    """
    lm = getattr(model, "language_model", None)
    if lm is not None:
        inner = getattr(lm, "model", None)
        if inner is not None and callable(inner):
            return inner
    for attr in ("model", "body", "transformer", "backbone"):
        cand = getattr(model, attr, None)
        if cand is not None and callable(cand):
            return cand
    return None


def _make_cache(model: Any, backbone: Any) -> list | None:
    """The model's own cache (hybrid architectures need their recurrent state objects)."""
    lm = getattr(model, "language_model", None)
    for owner in (backbone, lm, model):
        if owner is not None and hasattr(owner, "make_cache"):
            try:
                cache = owner.make_cache()
            except Exception:  # noqa: BLE001 - this owner cannot build one; try the next
                continue
            if cache:
                return list(cache)
    return None


def extract_hidden(output: Any, model: Any) -> Any:
    """Hidden states from the forms a forward can return; logits only as a loud last resort."""
    if isinstance(output, mx.array):
        return output
    if isinstance(output, (tuple, list)):
        return output[0]
    if hasattr(output, "last_hidden_state"):
        return output.last_hidden_state
    if getattr(output, "hidden_states", None):
        return output.hidden_states[-1]
    if hasattr(output, "logits"):
        logger.warning(
            "embedding fallback got logits (no hidden-state backbone for %s): the pooled vector is "
            "approximate and not a real embedding",
            type(model).__name__,
        )
        return output.logits
    raise ValueError(
        "model output has no hidden states or logits: cannot generate embeddings"
    )


def pooled_embeddings(
    model: Any,
    tokenizer: Any,
    texts: list[str],
    pooling: str = "MEAN",
    *,
    normalize: bool = True,
) -> list[list[float]]:
    """One pooled vector per text (``[]`` for a text with no tokens), optionally L2-normalised."""
    pooling = pooling.upper()
    if pooling not in POOLING_TYPES:
        raise ValueError(
            f"pooling must be one of {', '.join(POOLING_TYPES)}, got {pooling!r}"
        )
    backbone = resolve_backbone(model)
    out: list[list[float]] = []
    for text in texts:
        tokens = tokenizer.encode(text)
        if not tokens:
            out.append([])
            continue
        ids = mx.array([tokens])
        if backbone is None:
            hidden = extract_hidden(model(ids), model)
        else:
            cache = _make_cache(model, backbone)
            try:
                hidden = extract_hidden(
                    backbone(ids, cache=cache) if cache else backbone(ids), model
                )
            except TypeError:
                hidden = extract_hidden(backbone(ids), model)
        if pooling == "CLS":
            pooled = hidden[:, 0, :]
        elif pooling == "LAST":
            pooled = hidden[:, -1, :]
        else:
            pooled = mx.mean(hidden, axis=1)
        pooled = pooled.reshape(-1).astype(mx.float32)
        if normalize:
            pooled = pooled / mx.sqrt(mx.sum(pooled * pooled) + 1e-12)
        mx.eval(pooled)
        out.append(pooled.tolist())
    return out
