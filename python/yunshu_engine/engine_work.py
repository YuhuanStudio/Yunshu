"""The one engine-side call a router uses for work on the MLX thread.

``run_engine_work(engine, fn, ...)``: the owning engine takes the memory-ledger workspace lease (and counts the
request GPU-busy for the idle timer), holds itself against unload until the closure finishes (also when the
awaiting task is cancelled) and queues ``fn`` on the single MLX executor. ``run_unowned(fn, ...)`` is the same
queue for work no resident engine owns (loading a model, the Silero VAD, the cross-engine cache snapshot).
Routers import only from here, never from ``mlx_executor``.
"""

from __future__ import annotations

from typing import Any, cast

from .serving.work_scheduler import current_class


async def run_engine_work(engine, fn, *args, workspace: int = 0, cancel_event=None):
    """Run ``fn(*args)`` on the MLX thread as a request of ``engine`` (``workspace`` bytes admitted through the
    ledger first). An object with no ``run_on_mlx`` (a test double, the engine-less fallback) has no gate to hold
    and runs unowned. Every call asks the shared request-class policy before submission,
    including a single item and calls with slicing disabled. Cancellation is checked there too."""
    import asyncio

    gone = _gone(cancel_event)
    work = current_class.get()
    if work is not None:
        await work.turn(gone)
    if gone():
        raise asyncio.CancelledError("engine work cancelled before submission")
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
    engine,
    fn,
    items,
    *,
    workspace: int = 0,
    slice_ms: float | None = None,
    cancel_event=None,
):
    """``fn(list_of_items) -> list`` over ``items`` as several short MLX tasks instead of one long one.

    One MLX thread serves the main LLM's decode rounds and every aux call in submission order, so a single 300 ms
    embedding batch holds decode for 300 ms (measured: SPEC-28 step 1). Each slice here is its own task, queued
    only after the previous one finished, so at most one slice runs between two decode rounds. The first slice is
    one item; later slices hold as many items as the measured per-item time fits in ``slice_ms``
    (``YUNSHU_AUX_SLICE_MS``; 0 / unset = one task, the previous behaviour). Results are concatenated in order and
    each item is computed exactly as before, so the output does not change. A cancelled caller stops between
    slices (the remaining ones are never queued); so does a set ``cancel_event`` (a client disconnect), which raises
    ``asyncio.CancelledError``."""
    import time

    if slice_ms is None:
        from . import settings

        slice_ms = float(settings.get("YUNSHU_AUX_SLICE_MS") or 0.0)
    items = list(items)
    if slice_ms <= 0 or len(items) <= 1:
        return await run_engine_work(
            engine, fn, items, workspace=workspace, cancel_event=cancel_event
        )
    out: list = []
    i, k = 0, 1
    while i < len(items):
        chunk = items[i : i + k]
        t0 = time.monotonic()
        out.extend(
            await run_engine_work(
                engine, fn, chunk, workspace=workspace, cancel_event=cancel_event
            )
        )
        per_item = (time.monotonic() - t0) / len(chunk)
        k = max(1, int((slice_ms / 1000.0) / per_item)) if per_item > 0 else len(items)
        i += len(chunk)
    return out


def _gone(cancel_event):
    return lambda: cancel_event is not None and cancel_event.is_set()


def _drain(gen):
    try:
        while True:
            next(gen)
    except StopIteration as stop:
        return stop.value


def _advance(gen):
    try:
        next(gen)
    except StopIteration as stop:
        return True, stop.value
    return False, None


class OwnDraws:
    """The random state of one seeded job whose steps are interleaved with other work on the MLX thread.

    MLX's default sampler draws from one global state, so seeding it once and yielding between steps lets every other
    job move it. A seeded job keeps its own state and swaps it in for the time of each step. No seed: nothing moves.
    """

    def __init__(self, seed=None):
        self.seed = seed
        self._state = None

    def steps(self, make, *args, **kwargs):
        """``make(*args, **kwargs)``, an iterable made and advanced with this job's state in place."""
        if self.seed is None:
            yield from make(*args, **kwargs)
            return
        import mlx.core as mx

        def key() -> int:
            # the state is read-only from Python; a key is [high, low] words, which ``seed`` takes back as one integer
            high, low = cast(Any, mx.random.state)[0].tolist()
            return (int(high) << 32) | int(low)

        items = None
        while True:
            outer = key()
            try:
                mx.random.seed(int(self.seed) if self._state is None else self._state)
                if items is None:
                    items = iter(make(*args, **kwargs))
                try:
                    item = next(items)
                except StopIteration:
                    return
            finally:
                self._state = key()
                mx.random.seed(outer)
            yield item


async def run_stepped(
    engine,
    make_gen,
    *,
    workspace: int = 0,
    slice_ms: float | None = None,
    cancel_event=None,
):
    """Drive a generator whose yields are the places its work may pause (a diffusion step, a TTS chunk) as one engine
    task per advance, so a decode round of the main LLM runs between two of them (at most one aux step between rounds).

    ``make_gen()`` returns the generator; it is built and advanced on the MLX thread, and its return value is the
    result. The work is exactly what one task would have done, so the output does not change. ``slice_ms`` <= 0
    (``YUNSHU_AUX_SLICE_MS`` unset or 0) runs it to the end in one task, the previous behaviour. A cancelled caller or a
    set ``cancel_event`` stops before the next step and closes the generator on the MLX thread (its ``finally`` blocks
    run there). A background request pauses between two steps while an interactive one is served."""
    import asyncio
    import contextlib

    if slice_ms is None:
        from . import settings

        slice_ms = float(settings.get("YUNSHU_AUX_SLICE_MS") or 0.0)
    if slice_ms <= 0:
        return await run_engine_work(
            engine,
            lambda: _drain(make_gen()),
            workspace=workspace,
            cancel_event=cancel_event,
        )
    gen = await run_engine_work(engine, make_gen, cancel_event=cancel_event)
    try:
        while True:
            done, value = await run_engine_work(
                engine,
                _advance,
                gen,
                workspace=workspace,
                cancel_event=cancel_event,
            )
            if done:
                return value
    except BaseException:
        # Cleanup must run even while this request is background or disconnected: a
        # foreground request may be waiting for the memory its generator still holds.
        token = current_class.set(None)
        try:
            with contextlib.suppress(BaseException):
                await asyncio.shield(run_engine_work(engine, gen.close))
        finally:
            current_class.reset(token)
        raise
