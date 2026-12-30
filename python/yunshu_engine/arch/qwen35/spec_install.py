"""Speculative-drafter install for the packed families (Qwen3.5 and Flash-Next share the DFlash drafter stack).

``SpecInstall`` is a ``LoadHooks`` mixin: the engine asks the loaded family's hooks to prepare an external DFlash drafter
and to choose its copy / fast-tree plan, instead of importing this package. The Qwen3.5 MTP head loader is this family's;
Flash-Next overrides ``load_draft_head`` with its own."""

from __future__ import annotations

import logging
from typing import Any

from ... import settings

logger = logging.getLogger(__name__)


def configure_copy(
    language_model: Any, rows: int, *, invariant: bool, lane_projections: bool
) -> tuple[int, bool]:
    """Apply the copy-rows setting to this target. Returns (rows in effect, ``wide_lane``). Copy rounds run at whatever width
    the verify certifies, 8 rows included (an 8-row MoE geometry keeps copy; lead decision 2026-11-28): ``wide_lane`` is NOT a
    copy on/off gate, it says the 16+ row lane is certified (batch-invariant kernels, lane projections, verify limit >= 16),
    which is what the fast-tree warm-up and the long-context lane-sum policy need."""
    from yunshu_engine.arch.qwen35 import mtp_lane

    limit = mtp_lane.verify_max_rows(lane_projections, language_model)
    effective = mtp_lane.set_copy_rows(rows, limit)
    wide_lane = bool(effective >= 3 and invariant and lane_projections and limit >= 16)
    return effective, wide_lane


class SpecInstall:
    def load_draft_head(self, config: dict, model_path):
        from yunshu_engine.arch.qwen35.mlxvlm_mtp import _load_drafter_in_memory

        return _load_drafter_in_memory(model_path)

    def adapt_dflash_drafter(self, drafter, directory):
        from yunshu_engine.arch.qwen35 import dflash_plain

        return dflash_plain.adapt(drafter, directory)

    def prepare_dflash_drafter(self, drafter, lm, bits: int) -> None:
        # Quantized drafter (YUNSHU_DRAFT_BITS, default 8): drafts are verified, so this only trades acceptance for
        # drafter bytes per cycle (27B server, 8-bit: faster than the shipped weights at 1K-32K; 4-bit: +3-8% at
        # 1K-8K, -7% on 32K code).
        from yunshu_engine.arch.qwen35.dflash_context import (
            install as install_dflash_context,
        )
        from yunshu_engine.arch.qwen35.dflash_ring import install_context_projection
        from yunshu_engine.arch.qwen35.dflash_tree import (
            quantize_drafter,
            share_masks,
            stack_projections,
        )
        from yunshu_engine.blocks import window_store

        if bits:
            quantize_drafter(drafter, bits)
        share_masks()
        # K|V and gate|up as one matmul each (TensorFold lane_fuse): fewer dispatches.
        stack_projections(drafter)
        # every layer's context K|V from one (lane) matmul, as the ring reads them
        install_context_projection(drafter)
        # stored drafter windows are this drafter's captured target layers
        window_store.set_tag(
            tuple(
                getattr(getattr(drafter, "config", None), "target_layer_ids", ()) or ()
            )
        )
        # Project only the context window the drafter attends to.
        install_dflash_context(lm)

    def configure_dflash_serving(self, lm, drafter, kernels: dict) -> None:
        from yunshu_engine.arch.qwen35 import dflash_fast
        from yunshu_engine.kernels import arming as lane_sum_policy

        kernels["copy_rows"], kernels["copy_wide_lane"] = configure_copy(
            lm,
            settings.get("YUNSHU_SPEC_COPY_ROWS"),
            invariant=bool(kernels.get("invariant")),
            lane_projections=bool(kernels.get("lane_linear")),
        )
        if kernels["copy_wide_lane"] and kernels["copy_rows"] in (16, 32):
            if dflash_fast.supported(lm, drafter):
                lane_sum_policy.configure_sum_policy(True)
                kernels["lane_sum_identity"] = "long-context"
        if settings.get("YUNSHU_SPEC_TREE") == "auto" and kernels["copy_wide_lane"]:
            if dflash_fast.supported(lm, drafter):
                dflash_fast.prepare(drafter)
                kernels["dflash_fast"] = "short-context"
                try:
                    kernels["dflash_warm_rows"] = dflash_fast.warm_verify(lm)
                except Exception:  # a failed warm-up costs the first compiles
                    logger.warning("fast-tree verify warm-up failed", exc_info=True)
