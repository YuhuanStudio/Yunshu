"""Generic-layer install hooks: split-invariant prefill for the families whose layers were measured on real shapes."""

from __future__ import annotations

import logging

from ..manifest import LoadHooks

logger = logging.getLogger(__name__)

# config model_types (top level or text_config) whose prefill is split-invariant under kernels/split_stock.py
SPLIT_TYPES = frozenset(
    {
        "gemma4",
        "gemma4_text",
        "glm5_next",
        "glm5_next_text",
        # deepseek_v4 waits for SCOPE row P-2.1-dsv4-compress (layer 2 attn.wo_b, the KV compressor, is not span invariant)
    }
)
SPLIT_LABEL = "split64-generic-v1"
# P-2.1 lands after its TTFT cost is accepted (warm turns pay the padding to the stock floor, or the NAX tile route):
# until then the families above stay on the stock prefill.
ENGAGE_SPLIT_PREFILL = False


class GenericHooks(LoadHooks):
    """The hooks of every family without its own arch package (``registry.load_hooks`` falls back to them)."""

    _types: frozenset[str] = frozenset()
    _experts: int = 0

    def before_load(self, config: dict) -> None:
        text = config.get("text_config")
        found = {config.get("model_type")}
        if isinstance(text, dict):
            found.add(text.get("model_type"))
        self._types = frozenset(t for t in found if isinstance(t, str))
        cfg = text if isinstance(text, dict) else config
        self._experts = int(cfg.get("n_routed_experts") or 0)

    def install_split_prefill(self, lm) -> str | None:
        """Prefill rows computed at the full-chunk stock arithmetic whatever span they ran in (kernels/split_stock.py):
        every projection pads a short span to its calibrated floor, the round driver cuts the prompt on 64-row
        checkpoints, and the generic prefill runs inside the prefill scope. None for a model_type not listed."""
        if (
            not ENGAGE_SPLIT_PREFILL
            or not (self._types & SPLIT_TYPES)
            or not hasattr(lm, "named_modules")
        ):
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
        gdn_prefill.enable_split(self.family)
        lm._yunshu_split_generic = SPLIT_LABEL
        logger.info(
            "Split-invariant prefill engaged (generic): %d projections on %d layouts, %d expert switches, "
            "%d tiled-linear references, %d attention references, alignment=64",
            info["modules"],
            info["layouts"],
            switches,
            tiles,
            attention,
        )
        return SPLIT_LABEL
