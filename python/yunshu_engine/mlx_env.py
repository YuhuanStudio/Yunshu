"""MLX process environment a model load may set: one place, from a registered setting and the family's declared value.

MLX reads ``MLX_MAX_OPS_PER_BUFFER`` once, before the first GPU op, so the value only takes effect for the first model a
process loads; a later load asking for another value is told so instead of silently getting the first one.
"""

from __future__ import annotations

import logging
import os

from . import settings

logger = logging.getLogger(__name__)
_VAR = "MLX_MAX_OPS_PER_BUFFER"
_applied: list[
    str
] = []  # the value this process set (one entry once a load applied it)


def apply_ops_cap(family_default: int | None) -> str | None:
    """Set the Metal command-buffer op cap: ``YUNSHU_MLX_MAX_OPS_PER_BUFFER`` if set, else ``MLX_MAX_OPS_PER_BUFFER``
    from the environment (the operator's own), else the loading family's declared default (None: MLX's own).
    Returns the value now in force for the process, None when MLX's default holds."""
    wanted = settings.get("YUNSHU_MLX_MAX_OPS_PER_BUFFER")
    if wanted is None and _VAR not in os.environ and family_default is not None:
        wanted = family_default
    if wanted is None:
        return os.environ.get(_VAR)
    value = str(int(wanted))
    if _applied and _applied[0] != value:
        logger.warning(
            "%s=%s asked for by this model, but this process already runs with %s (MLX reads it once, "
            "before the first GPU op)",
            _VAR,
            value,
            _applied[0],
        )
        return _applied[0]
    os.environ[_VAR] = value
    if not _applied:
        _applied.append(value)
    return value


_MB_VAR = "MLX_MAX_MB_PER_BUFFER"
# MLX commits a Metal command buffer once the inputs bound to it pass this many MB (counted per array, whole). A decode step binds
# stacked expert weights of hundreds of MB per MoE layer and 100+ MB heads, so every such op ended a buffer: tens of commits and GPU
# gaps per step. Measured 2026-12-05 (Qwen4-35B-A3B oQ4e, M5 Max, greedy): plain decode +4.8 %, 4-row batch +6.7 %; the same output.
DEFAULT_MB_CAP = 65536
_mb_applied: list[str] = []


def apply_mb_cap() -> str:
    """Set the Metal command-buffer size cap: ``YUNSHU_MLX_MAX_MB_PER_BUFFER`` if set, else the operator's
    ``MLX_MAX_MB_PER_BUFFER``, else ``DEFAULT_MB_CAP``. One value per process (MLX reads it before the first GPU op)."""
    wanted = settings.get("YUNSHU_MLX_MAX_MB_PER_BUFFER")
    if wanted is None:
        if _MB_VAR in os.environ:
            return os.environ[_MB_VAR]
        wanted = DEFAULT_MB_CAP
    value = str(int(wanted))
    if _mb_applied and _mb_applied[0] != value:
        logger.warning(
            "%s=%s asked for by this load, but this process already runs with %s (MLX reads it once, before the first GPU op)",
            _MB_VAR,
            value,
            _mb_applied[0],
        )
        return _mb_applied[0]
    os.environ[_MB_VAR] = value
    if not _mb_applied:
        _mb_applied.append(value)
    return value
