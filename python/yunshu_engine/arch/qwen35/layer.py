"""The Qwen3.5-family model layer of the round driver (packed rows, ``DecodeBatch`` slot buffers).

Moved from ``round_driver/layer.py``: the round driver's layer registry finds it through the formats table ``layers``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import mlx.core as mx

from yunshu_engine.arch import registry as arch_registry
from yunshu_engine.arch.manifest import caps_view
from yunshu_engine.arch.qwen35 import forward
from yunshu_engine.blocks import span
from yunshu_engine.round_driver.batch import MAX_WINDOW, DecodeBatch
from yunshu_engine.round_driver.layer import Drafters, LayerCaps, _LayerBase


class PackedLayer(_LayerBase):
    """Qwen3.5 family (dense and MoE): ``forward.py`` packed rows, ``DecodeBatch`` slot buffers."""

    name = "qwen3_5"
    caps = LayerCaps(**caps_view(arch_registry.load("qwen35").MANIFEST))

    @classmethod
    def supports(cls, lm: Any) -> bool:
        # structural only (dense SwiGLU / Qwen3.5-MoE MLPs); the engine adds the spec family and the lane self-test
        return forward.supports(lm)

    def logits(self, hidden: mx.array) -> mx.array:
        return forward.logits(self.lm, hidden)  # driver.py:576-581

    def drafters(
        self,
        model: Any,
        *,
        drafter: Any,
        dflash_drafter: Any,
        plain_verify: bool,
        kv_format: str,
    ) -> Drafters:
        from yunshu_engine.arch.qwen35.mtp import MTPHead

        head = MTPHead(drafter, self.lm, self.logits) if drafter is not None else None
        dflash = None
        if dflash_drafter is not None or (plain_verify and drafter is None):
            from yunshu_engine.arch.qwen35 import tree_verify
            from yunshu_engine.arch.qwen35.dflash import DFlashBatch

            if kv_format == "int8":
                from ..kernels import int8_tile

                int8_tile.install()
                # fail loudly at load: no int8 tree-attention kernel installed means no int8 serve
                # (the in-graph reference is test-only and never a fallback)
                tree_verify.require_int8_kernels()
            dflash = DFlashBatch(model, dflash_drafter, kv_format)
        # MAX_DECODE_TOKENS - 1 (driver.py:71)
        return Drafters(head, dflash, MAX_WINDOW - 1)

    def decode_set(self, kv_format: str, dflash: Any = None) -> Any:
        verifier = (
            arch_registry.load("qwen35").LOAD_HOOKS().exact_speculative_verifier()
        )
        return (
            dflash if dflash is not None else DecodeBatch(self.lm, kv_format, verifier)
        )

    def begin_step(self, model: Any, drafted: bool) -> None:
        if drafted:
            from ..mrope import clear_rope_state

            clear_rope_state(model)

    def cut(self, row: Any, start: int, atom: Callable[[int], int]) -> int:
        return span.aligned_cut(row, start, atom)

    def span_end(
        self,
        row: Any,
        start: int,
        budget: int,
        *,
        atom: Callable[[int], int],
        scoring: bool = False,
    ) -> int:
        """Split-invariant prefill (nax matmul, BQ32 attention, chunked GDN): atoms merge into one segment
        (``blocks/span.py``), so the segment size never changes a prompt's output. ``scoring`` is generic-only."""
        return span.aligned_run(row, start, budget, atom)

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
        return cast(
            mx.array | None,
            forward.lane_forward(
                self.lm, seg, capture_ids=capture_ids, captured=captured
            ),
        )
