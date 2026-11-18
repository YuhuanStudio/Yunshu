"""The Flash-Next (Qwen4) model layer of the round driver (``flashnext.py`` HC/QSA/GDN/MoE forward).

Moved from ``round_driver/layer.py``: the round driver's layer registry finds it through the formats table ``layers``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import mlx.core as mx

from yunshu_engine.arch import registry as arch_registry
from yunshu_engine.arch.manifest import caps_view
from yunshu_engine.arch.qwen4 import flashnext
from yunshu_engine.blocks import span
from yunshu_engine.round_driver.layer import Drafters, LayerCaps, _LayerBase


class FlashNextLayer(_LayerBase):
    """Flash-Next (Qwen4): ``flashnext.py`` HC/QSA/GDN/MoE forward, ``FlashNextBatch``."""

    name = "flash_next"
    caps = LayerCaps(**caps_view(arch_registry.load("qwen4").MANIFEST))

    @classmethod
    def supports(cls, lm: Any) -> bool:
        return flashnext.is_flash_next(lm)  # driver.py:466

    def logits(self, hidden: mx.array) -> mx.array:
        return flashnext.logits(self.lm, hidden)  # driver.py:576-581

    def drafters(
        self,
        model: Any,
        *,
        drafter: Any,
        dflash_drafter: Any,
        plain_verify: bool,
        kv_format: str,
    ) -> Drafters:
        from yunshu_engine.arch.qwen4.flashnext_dflash import FlashNextDFlash

        head = (
            flashnext.FlashNextHead(drafter, self.lm, self.logits)
            if drafter is not None
            else None
        )
        dflash = (
            FlashNextDFlash(model, dflash_drafter, kv_format)
            if dflash_drafter is not None
            else None
        )
        return Drafters(head, dflash, flashnext.MAX_CHAIN - 1)

    def decode_set(self, kv_format: str, dflash: Any = None) -> Any:
        return (
            dflash
            if dflash is not None
            else flashnext.FlashNextBatch(self.lm, kv_format)
        )

    def span_end(
        self,
        row: Any,
        start: int,
        budget: int,
        *,
        atom: Callable[[int], int],
        scoring: bool = False,
    ) -> int:
        return span.grid_cut(row, start, atom)  # one span per grid cell, no run merge

    def decode_caches(self, driver: Any, row: Any) -> list | None:
        return flashnext.decode_caches(driver, row)

    def ple_prefetch(self, lm: Any) -> Any:
        # Flash-Next spans read their PLE rows from SSD on a background thread (None when in memory)
        from yunshu_engine.arch.qwen4 import ple_prefetch

        return ple_prefetch.attach(lm)

    def prefill(
        self,
        row: Any,
        seg: Any,
        start: int,
        end: int,
        *,
        capture_ids: Any = (),
        captured: list | None = None,
    ) -> mx.array | None:
        return flashnext.prefill(
            self.lm, seg, capture_ids=capture_ids, captured=captured
        )
