"""Generic-layer install hooks: split-invariant prefill for the families whose layers were measured on real shapes."""

from __future__ import annotations

import logging

from yunshu_engine import settings

from ..manifest import LoadHooks

logger = logging.getLogger(__name__)

# Split-invariant prefill is decided by the checkpoint's structure, not its name. The structure that qualifies is
# routed-expert MoE with full attention (glm5; YUNSHU_SPLIT_ROUTED). A KV compressor is not span invariant (SCOPE
# P-2.1-dsv4-compress); dense full-attention families were never bisected and keep the stock prefill. Sliding-window
# families (gemma4) keep the stock prefill: the split costs +36% warm TTFT at 8K and +27% at 32K for ~1% cold gain (paired A/B
# modv2-b29-split-windowed, 2026-11-23), so the windowed branch and its flag were deleted.


def has_kv_compressor(cfg: dict) -> bool:
    return any(int(r or 0) > 0 for r in (cfg.get("compress_ratios") or ()))


def split_capable(cfg: dict, *, routed_ok: bool | None = None) -> bool:
    """Whether a text config qualifies for the generic split prefill (see the notes above)."""
    if has_kv_compressor(cfg):
        return False
    if int(cfg.get("n_routed_experts") or 0) > 0:
        return (
            bool(settings.get("YUNSHU_SPLIT_ROUTED"))
            if routed_ok is None
            else routed_ok
        )
    return False


SPLIT_LABEL = "split64-generic-v1"


class GenericHooks(LoadHooks):
    """The hooks of every family without its own arch package (``registry.load_hooks`` falls back to them)."""

    _capable: bool = False
    _experts: int = 0

    def before_load(self, config: dict) -> None:
        text = config.get("text_config")
        cfg = text if isinstance(text, dict) else config
        self._capable = split_capable(cfg)
        if not self._capable and not has_kv_compressor(cfg):
            if int(cfg.get("n_routed_experts") or 0) > 0:
                logger.info(
                    "Split-invariant prefill (generic) is off for this structure: YUNSHU_SPLIT_ROUTED=0"
                )
        self._experts = int(cfg.get("n_routed_experts") or 0)

    def install_split_prefill(self, lm) -> str | None:
        """Prefill rows computed at the full-chunk stock arithmetic whatever span they ran in (kernels/split_stock.py):
        every projection pads a short span to its calibrated floor, the round driver cuts the prompt on 64-row
        checkpoints, and the generic prefill runs inside the prefill scope. None for a model_type not listed."""
        if not self._capable or not hasattr(lm, "named_modules"):
            return None
        from yunshu_engine.kernels import (
            gdn_prefill,
            split_attn,
            split_ops,
            split_stock,
        )

        info = split_stock.install(lm.named_modules())
        switches = split_ops.install_switch(lm.named_modules(), self._experts)
        tiles = split_ops.install_tiles() if switches else 0
        mla_rows = split_ops.install_mla_rows(lm.named_modules())
        attention = split_attn.install()
        if info["no_floor"]:
            from yunshu_engine import fallbacks

            fallbacks.record(
                "split_stock_no_floor",
                lambda: (
                    f"{len(info['no_floor'])} projection layouts without a floor: split prefill not engaged"
                ),
            )
            return None
        gdn_prefill.enable_for_family()
        lm._yunshu_split_generic = SPLIT_LABEL
        logger.info(
            "Split-invariant prefill engaged (generic): %d projections on %d layouts, %d expert switches, "
            "%d tiled-linear references, %d attention references, %d MLA row-padded projections, alignment=64",
            info["modules"],
            info["layouts"],
            switches,
            tiles,
            attention,
            mla_rows,
        )
        return SPLIT_LABEL
