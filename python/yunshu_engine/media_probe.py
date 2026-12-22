"""Does a model's prompt state in front of a medium depend on what comes after it? (SPEC-90, B-491)

The prefix cache may key each medium at its own position (``media_keys``) only if the state of the tokens before it is
the same whatever follows. That is a property of the model and its processor, so it is measured, not declared: two
prompts with the same head and a different later image go through the processor and ``get_input_embeddings`` as a real
request does, and everything the head positions get must be equal. Decoder layers are causal; the one way around that
is what these inputs carry (a mask row that attends forward, cross-attention states). An error is a refusal.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from typing import Any

logger = logging.getLogger(__name__)

# what a probe that found nothing returns (head positions get the same inputs); else the failing property
passed = ""


def compare_head(a: dict, b: dict, head: int, tokens: int) -> str:
    """The first input in which the ``head`` positions of two prompts' features differ (``a``: of ``tokens``
    positions), or ``passed``. ``a`` / ``b``: ``input_ids``-aligned kwargs as arrays."""
    import mlx.core as mx

    def differ(x: Any, y: Any) -> bool:
        if x.shape != y.shape:
            return True
        if x.dtype == mx.bool_:
            return not bool(mx.array_equal(x, y).item())
        return not bool(mx.allclose(x, y, rtol=1e-3, atol=1e-3).item())

    for name in sorted(set(a) | set(b)):
        x, y = a.get(name), b.get(name)
        if "cross_attention" in name and (x is not None or y is not None):
            return "cross-attention states reach every later token"
        if x is None or y is None:
            if x is not y and name != "rope_deltas":
                return f"{name} only in one prompt"
            continue
        if not isinstance(x, mx.array) or name == "rope_deltas":
            continue  # the decode offset is per request
        if name == "inputs_embeds":
            if differ(x[:, :head], y[:, :head]):
                return "embeddings"
        elif name == "attention_mask_4d":
            if differ(x[..., :head, :head], y[..., :head, :head]):
                return "attention mask"
            later = x[..., :head, head:]
            if later.size and bool(
                (later if x.dtype == mx.bool_ else later > -1e8).any().item()
            ):
                return "the head attends to later tokens"
        elif name == "position_ids" and x.ndim == 3 and x.shape[2] >= head:
            if differ(x[..., :head], y[..., :head]):
                return "positions"
        elif x.ndim >= 2 and x.shape[1] == tokens:
            if differ(x[:, :head], y[:, :head]):
                return name
    return passed


def probe(
    run: Callable[[list], tuple[list[int], dict]],
    images: Sequence[Any],
    media: set[int],
) -> tuple[str, float]:
    """``(failed property or ``passed``, seconds)``. ``run(images)`` prepares one prompt holding those images in order and
    returns its token ids and features; ``images``: three pictures, the last two of different sizes."""
    start = time.perf_counter()
    try:
        first, second, other = images
        ids_a, a = run([first, second])
        ids_b, b = run([first, other])
        runs = [i for i, t in enumerate(ids_a) if t in media]
        if not runs:
            raise ValueError("no media placeholders in the probe prompt")
        head = runs[0]
        while head + 1 < len(ids_a) and ids_a[head + 1] in media:
            head += 1
        later = next((i for i in runs if i > head), None)
        if later is None:
            raise ValueError("the two probe images share one placeholder run")
        if ids_a[:later] != ids_b[:later]:
            return "token ids", time.perf_counter() - start
        failed = compare_head(a, b, later, len(ids_a))
    except Exception as exc:  # noqa: BLE001 - fail closed: what cannot be probed is not keyed by span
        logger.warning("media prefix probe failed", exc_info=True)
        failed = f"probe error: {type(exc).__name__}"
    return failed, time.perf_counter() - start
