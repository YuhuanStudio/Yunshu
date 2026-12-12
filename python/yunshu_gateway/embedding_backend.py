"""Embedding vectors for scoring-style callers (/v1/score, /v1/rerank, /v1/classify, web research ranking).

One place that knows how to ask an embedder (text, multimodal VL, or a language model's pooled hidden states)
for vectors; the router and the research ranker both call it.
"""

from __future__ import annotations

import math
from typing import cast


async def get_embeddings(
    engine, texts: list[str], normalize: bool = True
) -> list[list[float]]:
    """Get embeddings for scoring tasks.

    ``normalize=True`` (default) L2-normalizes — correct for cosine similarity.
    ``normalize=False`` returns raw pooled vectors — REQUIRED for ``dot`` and
    ``euclidean`` scoring: on unit vectors a dot product collapses to cosine and
    euclidean distance becomes a monotone re-encoding of cosine, so both would
    silently return cosine-equivalent scores instead of the requested metric.

    Uses engine.embed() when available; falls back to raw hidden-state extraction
    + mean pooling.
    """
    from yunshu_engine.vl_embedding_engine import VLEmbeddingEngine

    if isinstance(engine, VLEmbeddingEngine):
        # Multimodal VL embedder: embed() is async and takes no `normalize` kwarg
        # (it runs on its own executor). The generic run_in_executor(partial(...))
        # path would hand back an un-awaited coroutine / TypeError → 500.
        vecs: list[list[float]] = await engine.embed(list(texts))
        if normalize:
            vecs = [l2_normalize(v) for v in vecs]
        return vecs

    if hasattr(engine, "embed"):
        from yunshu_engine.engine_work import run_sliced

        return cast(
            list[list[float]],
            await run_sliced(
                engine, lambda part: engine.embed(part, normalize=normalize), texts
            ),
        )

    return await fallback_embeddings(engine, texts, "MEAN", normalize=normalize)


async def engine_run_on_mlx(engine, fn, *args):
    """Run ``fn`` on the MLX thread through the owning engine, so its in-flight count covers the call and
    an unload waits for it. An object that is not a resident engine (a test double, the ANE path) has no
    gate to hold and goes to the bare executor."""
    from yunshu_engine.engine_work import run_engine_work

    return await run_engine_work(engine, fn, *args)


def l2_normalize(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


async def fallback_embeddings(
    engine,
    texts: list[str],
    pooling_type: str,
    normalize: bool = False,
) -> list[list[float]]:
    """Pooled hidden states of the served language model (CLS / MEAN / LAST), optionally L2-normalised."""
    from yunshu_engine.hidden_pooling import pooled_embeddings

    tokenizer = getattr(engine, "_tokenizer", None)
    model = getattr(engine, "_model", None)
    if tokenizer is None or model is None:
        raise ValueError(
            "This model cannot produce embeddings; load an embedding model for /v1/score, /v1/rerank, /v1/pooling and /v1/classify"
        )
    try:
        return cast(
            list[list[float]],
            await engine_run_on_mlx(
                engine,
                lambda: pooled_embeddings(
                    model, tokenizer, texts, pooling_type, normalize=normalize
                ),
            ),
        )
    except (AttributeError, TypeError):
        # e.g. hybrid / linear-attention backbones that need a decode cache to run.
        raise ValueError(
            "This model architecture cannot be used as a text embedder; load a dedicated "
            "embedding model"
        ) from None
