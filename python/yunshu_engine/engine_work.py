"""The one engine-side call a router uses for work on the MLX thread.

``run_engine_work(engine, fn, ...)``: the owning engine takes the memory-ledger workspace lease (and counts the
request GPU-busy for the idle timer), holds itself against unload until the closure finishes (also when the
awaiting task is cancelled) and queues ``fn`` on the single MLX executor. ``run_unowned(fn, ...)`` is the same
queue for work no resident engine owns (loading a model, the Silero VAD, the cross-engine cache snapshot).
Routers import only from here, never from ``mlx_executor``.
"""

from __future__ import annotations


async def run_engine_work(engine, fn, *args, workspace: int = 0):
    """Run ``fn(*args)`` on the MLX thread as a request of ``engine`` (``workspace`` bytes admitted through the
    ledger first). An object with no ``run_on_mlx`` (a test double, the engine-less fallback) has no gate to hold
    and runs unowned."""
    own = getattr(engine, "run_on_mlx", None)
    if callable(own):
        return await (
            own(fn, *args, workspace=workspace) if workspace else own(fn, *args)
        )
    return await run_unowned(fn, *args)


async def run_unowned(fn, *args):
    """Run ``fn(*args)`` on the MLX thread with no engine to hold; where MLX is not installed there is nothing to
    serialize against and it runs inline."""
    try:
        from .mlx_executor import run_on_mlx
    except ImportError:
        return fn(*args)
    return await run_on_mlx(fn, *args)
