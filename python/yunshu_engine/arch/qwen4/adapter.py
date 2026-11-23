"""The Flash-Next (Qwen4) family adapter: the ``FlashNextLayer`` methods as stage functions (MODM M-1 A2b).

Same code as ``layer.py::FlashNextLayer``, moved into functions that take the layer first (``self`` becomes
``layer``). The old class stays until the cutover. ``round_driver/composed.py::ComposedLayer`` runs these stages.
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx

from yunshu_engine.arch.adapter import FamilyAdapter, Stages
from yunshu_engine.arch.qwen4 import flashnext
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
    return Drafters(head, dflash, flashnext.MAX_CHAIN - 1)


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
    # cutover: moves to kernels
    from yunshu_engine.arch.qwen35.layer import clear_group_sums

    clear_group_sums()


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
        ple_prefetch=ple_prefetch,
    ),
    init=None,
    aligned_spans=False,
    scoring_span=None,
    exclusive=True,
)
