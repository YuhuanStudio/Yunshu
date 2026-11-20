"""The MTP lane's configuration and state for the round driver: the verify window width, the copy-round row budget, the request's
tool-call guide and full prompt ids.

The single-request MTP round loop (``rounds``) and the graft verifier it used are gone: serving runs every MTP row on the round driver
(``round_driver/``), whose verify, accept and commit are the shared speculative block. What stays is the state the driver and the
kernel setup read (``_STATE``, ``set_copy_rows``, ``copy_rows_for_model``, ``verify_max_rows``, ``set_context``).
"""

from __future__ import annotations

import logging
from typing import Any, cast

logger = logging.getLogger(__name__)

_STATE: dict = {
    "enabled": True,
    "window": 0,
    "profile": None,
    "guide": None,
    "context": None,  # the request's FULL prompt ids (not the tail after a prefix hit)
    "copy_rows": 32,  # verify rows a copy round may use (0: copy rounds off)
}


def set_guide(guide: Any) -> None:
    """The tool-call guide of the request the lane is stepping (None: none)."""
    _STATE["guide"] = guide


def set_context(ids: Any) -> None:
    """The full prompt ids of the request the lane is stepping (None: none). The
    copy drafter indexes all of them, however much of the prompt a prefix-cache
    hit skipped."""
    _STATE["context"] = ids
    from yunshu_engine.kernels import arming

    arming.set_sum_context(ids)


def verify_max_rows(lane_projections: bool, language_model: Any = None) -> int:
    """Verify window width; a width below 32 is a counted fallback."""
    from yunshu_engine import fallbacks

    rows = _verify_max_rows(lane_projections, language_model)
    if rows < 32:
        fallbacks.record(
            "verify_max_rows_narrow",
            f"verify window {rows} rows (lane not certified wider)",
        )
    return rows


def _verify_max_rows(lane_projections: bool, language_model: Any = None) -> int:
    """Widest verify window whose rows equal plain decode: with the lane
    projections and the tile attention kernel the fused GDN, tile attention and
    lane matmul are row-invariant to 32 rows; otherwise (sg8 / packed
    projections) 8."""
    from yunshu_engine.kernels import ragged_attention as ra

    if (
        not lane_projections
        or not ra.tile_ready()
        or bool(getattr(language_model, "_yunshu_lane_skipped", 0))
    ):
        return 8
    if language_model is not None:
        for layer in language_model.model.layers:
            # Expert projections are not converted to LaneLinear; their
            # wider-row arithmetic has not been certified by this lane.
            if hasattr(getattr(layer, "mlp", None), "switch_mlp"):
                return 8
            if layer.is_linear:
                continue
            attention = layer.self_attn
            if (
                attention.head_dim != 256
                or attention.num_attention_heads // attention.num_key_value_heads > 8
            ):
                return 8
    return ra.MAX_WINDOW


def set_copy_rows(rows: int, limit: int | None = None) -> int:
    """Verify rows a copy round may use (drafts <= rows - 1); 0 turns copy rounds
    off. ``limit`` is the verify's real maximum width (``verify_max_rows``); the
    rows are capped to it. Returns the rows in effect."""
    rows = max(0, int(rows))
    if limit is not None:
        rows = min(rows, max(0, int(limit)))
    _STATE["copy_rows"] = rows
    return rows


def copy_rows_for_model(language_model: Any, rows: int | None = None) -> int:
    """Recheck the current target, even if another loaded engine set the lane's
    process-global copy preference after this engine was constructed."""
    rows = int(_STATE["copy_rows"] if rows is None else rows)
    if rows < 3:
        return rows
    layers = getattr(getattr(language_model, "model", None), "layers", None)
    if not layers:  # unknown projection geometry keeps the conservative bound
        return min(rows, 8)
    from yunshu_engine.blocks.linear import LaneLinear

    layer = layers[0]
    projection = (
        layer.linear_attn.in_proj_qkv if layer.is_linear else layer.self_attn.q_proj
    )
    return min(
        rows, verify_max_rows(isinstance(projection, LaneLinear), language_model)
    )


def set_profile(enabled: bool) -> dict | None:
    """Collect per-phase host wall time of the rounds (research aid): returns the
    accumulator dict (phase -> seconds, ``cycles``) or None."""
    _STATE["profile"] = {"cycles": 0} if enabled else None
    return cast("dict | None", _STATE["profile"])


def set_enabled(enabled: bool) -> None:
    _STATE["enabled"] = bool(enabled)


def set_window(window: int) -> None:
    """Prompt positions the head absorbs (0: all of them)."""
    _STATE["window"] = max(0, int(window))


__all__ = ["set_enabled", "set_window"]
