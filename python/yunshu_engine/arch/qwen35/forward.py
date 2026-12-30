# Upstream (inspired): ashhart/TensorFold (MIT) src/tensorfold/kernels/qwen/dense/v1/lane_multi.py, src/tensorfold/kernels/qwen/dense/v1/lane_glue.py @ 34bae79a
"""Qwen3.5 prefill and logits entry points for the round driver.

``lane_forward`` runs one segment (one row's chunk of its prompt, with the row's own caches) through the model's own
decoder under the prefill kernel scope; ``logits`` is the LM head over hidden rows (a lane projection once converted).
Decoding rows run in ``batch.DecodeBatch``, not here.
"""

from __future__ import annotations

import contextlib
from typing import Any, cast

import mlx.core as mx
import mlx.nn as nn

from yunshu_engine.blocks.span import Segment

from ...blocks.owned import unbound_class


def supports(language_model: Any) -> bool:
    """Qwen3.5-family text decoder (hybrid GDN + full attention), dense or sparse MoE (qwen3_5_moe)."""
    return unsupported_reason(language_model) is None


def unsupported_reason(language_model: Any) -> str | None:
    """Explain the same structural decision used by the packed layer probe."""
    try:
        from mlx_vlm.models.qwen3_5 import language as q35
    except ImportError:  # pragma: no cover
        return "mlx_vlm.models.qwen3_5.language is unavailable"
    inner = getattr(language_model, "model", None)
    if not isinstance(inner, q35.Qwen3_5Model):
        return f"model has unsupported decoder class {type(inner).__module__}.{type(inner).__name__}"
    for index, layer in enumerate(inner.layers):
        if not _known_mlp(getattr(layer, "mlp", None)):
            return (
                f"layer {index} mlp lacks the dense or sparse MoE projection properties"
            )
    return None


def _known_mlp(mlp: Any) -> bool:
    """A dense SwiGLU MLP, or the Qwen3.5-MoE sparse block (router, routed experts, shared expert)."""
    if all(hasattr(mlp, n) for n in ("gate_proj", "up_proj", "down_proj")):
        return True
    return all(
        hasattr(mlp, n)
        for n in ("gate", "switch_mlp", "shared_expert", "shared_expert_gate", "top_k")
    )


DENSE_LANE_ROWS = (
    8  # main's dense lane attends this many query rows or fewer on the tile kernel
)


@contextlib.contextmanager
def _dense_lane_tail(seg: Segment):
    """A prompt tail of 1..8 rows attends through the ragged token-tile kernel, as in main's lone
    (speculative) lane: ``ragged_kv.set_dense_lane`` routes a single-row KVCache's attention of up to
    8 query rows there (the same per-token bits as decode and verify), while 9 rows and more keep
    the prefill attention (BQ kernels). Found with the layer-checksum probe on a 135-token prompt
    (128 + a 7-row tail): the 128-row span was identical, the tail identical through layers 0-2 and
    different at the first full-attention layer; a 189-token prompt (61-row tail) was identical."""
    if not 1 <= seg.length <= DENSE_LANE_ROWS:
        yield
        return
    from yunshu_engine.blocks import kv as ragged_kv

    previous = ragged_kv.dense_lane_active()
    ragged_kv.set_dense_lane(True)
    try:
        yield
    finally:
        ragged_kv.set_dense_lane(previous)


def lane_forward(language_model: Any, seg: Segment, *, capture_ids=(), captured=None):
    from yunshu_engine.kernels import gdn_prefill

    sink: list[Any] | None = [] if captured is not None else None
    # short tails take the tail scope, as the lane does
    scope = gdn_prefill.span_scope(int(seg.tokens.shape[0]), seg.split)
    with scope, _dense_lane_tail(seg):
        media = {}
        if seg.embeds is not None:
            media["inputs_embeds"] = seg.embeds[None]
        if seg.position_ids is not None:
            media["position_ids"] = seg.position_ids[:, None, :]
        h = language_model.model(
            seg.tokens[None].astype(mx.int32),
            cache=seg.cache,
            capture_layer_ids=list(capture_ids) if sink is not None else None,
            hidden_sink=sink,
            **media,
        )
    if sink is not None:
        captured.extend(x[0] for x in sink)
    return h[0]


def logits(language_model: Any, hidden: mx.array) -> mx.array:
    """LM head over hidden rows ``[R, D]`` (a lane projection once converted;
    tied embeddings use ``round_driver`` 's lane head when available)."""
    head = getattr(language_model, "_yunshu_lane_head", None)
    if head is not None:
        return cast(mx.array, head(hidden))
    if language_model.args.tie_word_embeddings:
        owner = language_model.model.embed_tokens
        dense = owner.as_linear
    else:
        owner = language_model.lm_head
        dense = owner
    if int(hidden.shape[0]) == 1 or not _float_head(owner):
        # A quantized or lane head (LaneLinear: row-invariant by construction) keeps one call over R
        # rows, the arithmetic the 27B identity gates pass on. (2026-11-08: routing the 27B's LaneLinear
        # lm_head through the per-row loop below cost ~11 ms per verify round, -28% decode at 1K; yv
        # bisect 355610644.)
        return cast(mx.array, dense(hidden))
    # An unquantized (float) head without a lane head: a GEMM over R rows is not row-invariant (its
    # tiling follows R), so each row takes the single-row GEMV a plain decode step makes.
    return mx.concatenate(
        [dense(hidden[i : i + 1]) for i in range(int(hidden.shape[0]))]
    )


def _float_head(module: Any) -> bool:
    """A plain floating-point Linear / Embedding head (an unquantized checkpoint): the only kind whose
    R-row GEMM is not row-invariant and therefore needs the per-row loop."""

    return unbound_class(type(module)) in (nn.Linear, nn.Embedding)


__all__ = ["lane_forward", "logits", "supports"]
