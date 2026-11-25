"""Run engine work on the single MLX thread."""

from __future__ import annotations

import inspect
import logging

logger = logging.getLogger(__name__)


def accepts_language(fn) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return "language" in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


async def run_on_mlx(fn, *args):
    """Run ``fn`` on the engine's single MLX executor thread (the Silero VAD has no resident engine)."""
    from yunshu_engine.engine_work import run_unowned

    return await run_unowned(fn, *args)
