"""Device-side invalid-distribution marker, read with the token IDs already in flight."""

from __future__ import annotations

import mlx.core as mx

# A negative ID cannot be a model token. A queued forward replaces it with a safe
# ID before embedding; the host ends the row when its normal token read sees it.
NONFINITE_TOKEN = -1


def checked_tokens(
    tokens: mx.array,
    logits: mx.array,
    *,
    normalizer: mx.array | None = None,
) -> mx.array:
    """Read validity with the token ID, reusing the draw's logsumexp reduction.

    A valid model row has no NaN/+inf and at least one finite candidate. Model
    implementations may ban their own placeholder IDs with -inf. Its logsumexp
    is finite exactly in that case. No evaluation or host read occurs here.
    """
    if normalizer is None:
        normalizer = mx.logsumexp(logits, axis=-1, keepdims=True)
    return mx.where(
        mx.isfinite(normalizer).reshape(tokens.shape),
        tokens.astype(mx.int32),
        NONFINITE_TOKEN,
    )


def safe_tokens(tokens: mx.array) -> mx.array:
    """A row may have one forward queued before the host sees its marker."""
    return mx.maximum(tokens, 0)
