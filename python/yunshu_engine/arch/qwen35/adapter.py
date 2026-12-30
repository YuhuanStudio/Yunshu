"""The Qwen3.5 family as a ``FamilyAdapter`` (MODM M-1, DESIGN section 1).

Stage functions that take the layer first; they run inside ``round_driver/composed.py::ComposedLayer``.
"""

from __future__ import annotations

from typing import Any, cast

import mlx.core as mx

from yunshu_engine.arch import registry as arch_registry
from yunshu_engine.arch.adapter import FamilyAdapter, Stages
from yunshu_engine.arch.qwen35 import forward
from yunshu_engine.arch.qwen35.decode_batch import DecodeBatch
from yunshu_engine.kernels.group_sums import clear_group_sums
from yunshu_engine.round_driver.batch import MAX_WINDOW
from yunshu_engine.round_driver.layer import Drafters


def _logits(layer: Any, hidden: mx.array) -> mx.array:
    return forward.logits(layer.lm, hidden)  # driver.py:576-581


def _drafters(
    layer: Any,
    model: Any,
    *,
    drafter: Any,
    dflash_drafter: Any,
    plain_verify: bool,
    kv_format: str,
) -> Drafters:
    from yunshu_engine.arch.qwen35.mtp import MTPHead

    head = MTPHead(drafter, layer.lm, layer.logits) if drafter is not None else None
    dflash = None
    if kv_format == "int8":
        from yunshu_engine.arch.qwen35 import tree_verify
        from yunshu_engine.kernels import int8_tile

        int8_tile.install()
        # fail loudly at load: no int8 tree-attention kernel installed means no int8 serve
        # (the in-graph reference is test-only and never a fallback)
        tree_verify.require_int8_kernels()
    if dflash_drafter is not None:
        from yunshu_engine.arch.qwen35.dflash import DFlashBatch

        dflash = DFlashBatch(model, dflash_drafter, kv_format)
    # MAX_DECODE_TOKENS - 1 (driver.py:71)
    from yunshu_engine.arch.qwen35.mtp_lane import copy_rows_for_model

    # a copied run is a chain window of the head's decode set: at most the tile kernel's token window (MAX_WINDOW - 1
    # drafts), and no wider than the packed verify keeps bit-equal to plain decode (verify_max_rows)
    copy_depth = min(MAX_WINDOW - 1, max(0, copy_rows_for_model(layer.lm) - 1))
    return Drafters(head, dflash, MAX_WINDOW - 1, copy_depth=copy_depth)


def _decode_set(layer: Any, kv_format: str, dflash: Any = None) -> Any:
    verifier = (
        arch_registry.load("qwen35").LOAD_HOOKS().exact_speculative_verifier(layer.lm)
    )
    return dflash if dflash is not None else DecodeBatch(layer.lm, kv_format, verifier)


def _begin_step(layer: Any, model: Any, drafted: bool) -> None:
    if drafted:
        from yunshu_engine.mrope import clear_rope_state

        clear_rope_state(model)


def _prefill(
    layer: Any,
    row: Any,
    seg: Any,
    start: int,
    end: int,
    *,
    capture_ids: Any = (),
    captured: list | None = None,
) -> mx.array | None:
    kept = len(captured) if captured is not None else 0

    def step() -> mx.array | None:
        if captured is not None:
            # a rerun after an ANE failure starts this step's capture again
            del captured[kept:]
        return cast(
            mx.array | None,
            forward.lane_forward(
                layer.lm, seg, capture_ids=capture_ids, captured=captured
            ),
        )

    # YUNSHU_ANE_FFN_SPLIT=splash: the dense FFN of this single-row prompt step is split with the Neural Engine
    # (None runtime: the GPU runs the FFN alone); an ANE failure restores the caches and reruns the step
    from yunshu_engine import ane_ffn_runtime

    runtime = ane_ffn_runtime.runtime_of(layer.lm)
    if runtime is None:
        return step()
    return cast(mx.array | None, ane_ffn_runtime.guarded(runtime, seg.cache, step))


def _clear_verify_state(layer: Any) -> None:
    clear_group_sums()


ADAPTER = FamilyAdapter(
    name="qwen3_5",
    arch="qwen35",
    probe=forward.supports,
    stages=Stages(
        decode_set=_decode_set,
        prefill=_prefill,
        new_cache=None,
        logits=_logits,
        drafters=_drafters,
        begin_step=_begin_step,
        clear_verify_state=_clear_verify_state,
    ),
    init=None,
    aligned_spans=True,
    inline_tail_why="measured slower: on Qwen3.8-27B (1485-token prompt, checkpoint 1472) running the whole prompt as one span costs cold TTFT +4% (1.372 s -> 1.426 s, median of 3), because the 21 tail rows leave the lane projections and the split GDN body runs two step-kernel calls; the tail pass stays",
    scoring_span=None,
    exclusive=False,
    serves={
        (
            "attention",
            "gated_delta",
        ): "the GDN window / split kernels installed on the linear-attention module (blocks.gdn_window, gdn_split)",
        (
            "mlp",
            "swiglu_dense",
        ): "the lane projections and fused SwiGLU installed on the model's own MLP (blocks.linear, fused_swiglu_xsum)",
        (
            "mlp",
            "routed_moe",
        ): "blocks.mlp_routed RoutedMoE rows through the packed forward",
    },
)
