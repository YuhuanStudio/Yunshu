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


async def run_sliced(
    engine, fn, items, *, workspace: int = 0, slice_ms: float | None = None
):
    """``fn(list_of_items) -> list`` over ``items`` as several short MLX tasks instead of one long one.

    One MLX thread serves the main LLM's decode rounds and every aux call in submission order, so a single 300 ms
    embedding batch holds decode for 300 ms (measured: SPEC-28 step 1). Each slice here is its own task, queued
    only after the previous one finished, so at most one slice runs between two decode rounds. The first slice is
    one item; later slices hold as many items as the measured per-item time fits in ``slice_ms``
    (``YUNSHU_AUX_SLICE_MS``; 0 / unset = one task, the previous behaviour). Results are concatenated in order and
    each item is computed exactly as before, so the output does not change. A cancelled caller stops between
    slices (the remaining ones are never queued)."""
    import time

    if slice_ms is None:
        from . import settings

        slice_ms = float(settings.get("YUNSHU_AUX_SLICE_MS") or 0.0)
    items = list(items)
    if slice_ms <= 0 or len(items) <= 1:
        return await run_engine_work(engine, fn, items, workspace=workspace)
    out: list = []
    i, k = 0, 1
    while i < len(items):
        chunk = items[i : i + k]
        t0 = time.monotonic()
        out.extend(await run_engine_work(engine, fn, chunk, workspace=workspace))
        per_item = (time.monotonic() - t0) / len(chunk)
        k = max(1, int((slice_ms / 1000.0) / per_item)) if per_item > 0 else len(items)
        i += len(chunk)
    return out
