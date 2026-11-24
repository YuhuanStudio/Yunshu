"""Run engine work on the single MLX thread."""

from __future__ import annotations

import inspect
import logging

logger = logging.getLogger(__name__)


def _accepts_language(fn) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return "language" in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


async def _run_on_mlx(fn, *args):
    """Run ``fn`` on the engine's single MLX executor thread (all MLX work is serialized
    there); where MLX is not installed there is nothing to serialize against."""
    try:
        from yunshu_engine.mlx_executor import run_on_mlx
    except ImportError:
        return fn(*args)
    return await run_on_mlx(fn, *args)
