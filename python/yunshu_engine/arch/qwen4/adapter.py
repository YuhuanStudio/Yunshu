"""The Flash-Next (Qwen4) family adapter: the layer methods as stage functions (MODM M-1 A2b).

Functions that take the layer first. ``round_driver/composed.py::ComposedLayer`` runs these stages.
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx

from yunshu_engine.arch.adapter import FamilyAdapter, Stages
from yunshu_engine.arch.qwen4 import flashnext
from yunshu_engine.kernels.group_sums import clear_group_sums
from yunshu_engine.round_driver.layer import Drafters


def logits(layer: Any, hidden: mx.array) -> mx.array:
    return flashnext.logits(layer.lm, hidden)  # driver.py:576-581


def drafters(
    layer: Any,
    model: Any,
    *,
    drafter: Any,
    dflash_drafter: Any,
    plain_verify: bool,
    kv_format: str,
) -> Any:
    from yunshu_engine.arch.qwen4.flashnext_dflash import FlashNextDFlash

    head = (
        flashnext.FlashNextHead(drafter, layer.lm, layer.logits)
        if drafter is not None
        else None
    )
    dflash = (
        FlashNextDFlash(model, dflash_drafter, kv_format)
        if dflash_drafter is not None
        else None
    )
    if head is not None and dflash is not None:
        dflash.head = head  # dmtp: the lane's non-DFlash step is the head's MTP round
    return Drafters(
        head,
        dflash,
        flashnext.MAX_CHAIN - 1,
        copy_depth=flashnext.COPY_DEPTH,
        solo_draft=flashnext.Tune.SOLO_DRAFT,
    )


def decode_set(layer: Any, kv_format: str, dflash: Any = None) -> Any:
    return (
        dflash if dflash is not None else flashnext.FlashNextBatch(layer.lm, kv_format)
    )


def prefill(
    layer: Any,
    row: Any,
    seg: Any,
    start: int,
    end: int,
    *,
    capture_ids: Any = (),
    captured: list | None = None,
) -> mx.array | None:
    return flashnext.prefill(layer.lm, seg, capture_ids=capture_ids, captured=captured)


def decode_caches(layer: Any, driver: Any, row: Any) -> list | None:
    return flashnext.decode_caches(driver, row)


def clear_verify_state(layer: Any) -> None:
    clear_group_sums()


def verify_path(layer: Any) -> str:
    # the measured-shape gate's current dispatch decision (SPEC-27 lead review 12-15): the
    # driver tags step-cost observations with it and prices allocations from the matching
    # curve, so a declined (per-row) regime is priced from measured per-row steps, never from
    # the batched curve's keys. The kernel module loads at runtime like the family's others.
    from yunshu_engine.arch.qwen4.kernels import qwen4_gdn

    return qwen4_gdn.verify_dispatch_mode()


def ple_prefetch(layer: Any, lm: Any) -> Any:
    # Flash-Next spans read their PLE rows from SSD on a background thread (None when in memory)
    from yunshu_engine.arch.qwen4 import ple_prefetch as ple

    return ple.attach(lm)


ADAPTER = FamilyAdapter(
    name="flash_next",
    arch="qwen4",
    probe=flashnext.is_flash_next,
    stages=Stages(
        decode_set=decode_set,
        prefill=prefill,
        logits=logits,
        drafters=drafters,
        decode_caches=decode_caches,
        clear_verify_state=clear_verify_state,
        verify_path=verify_path,
        ple_prefetch=ple_prefetch,
    ),
    init=None,
    aligned_spans=False,
    inline_tail=True,
    scoring_span=None,
    exclusive=True,
    serves={
        (
            "attention",
            "gated_delta",
        ): "the family's own chunked GDN (arch/qwen4/kernels/qwen4_gdn.py)",
        (
            "attention",
            "other",
        ): "the QSA attention chain kernels (arch/qwen4 flashnext forward), the family's own block",
        (
            "kv",
            "other",
        ): "the QSAKVCache row caches (K/V, indexer keys, block summaries), the family's own",
        (
            "mlp",
            "routed_moe",
        ): "fused router + experts (arch/qwen4/kernels/tf_flash_next)",
        (
            "mlp",
            "other",
        ): "the family's own MoE layer with its shared expert (flashnext forward)",
    },
)
