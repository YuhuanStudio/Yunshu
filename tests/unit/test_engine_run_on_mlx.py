"""A router that pooled / embedded on the global MLX executor was invisible to the engine, so a non-forced
unload (TTL, memory pressure) could tear the model down under it. Engine.run_on_mlx / ModalityEngine.run_on_mlx
hold the in-flight count until the closure FINISHES, also when the awaiting task is cancelled."""

from __future__ import annotations

import asyncio
import threading

import pytest

from yunshu_engine.active_tracking import ActiveRequestMixin
from yunshu_gateway.embedding_backend import engine_run_on_mlx


class _Eng(ActiveRequestMixin):
    pass


@pytest.mark.asyncio
async def test_engine_is_busy_while_a_router_closure_runs():
    eng = _Eng()
    started, release = threading.Event(), threading.Event()
    seen = {}

    def work():
        started.set()
        release.wait(5)
        return 7

    task = asyncio.ensure_future(engine_run_on_mlx(eng, work))
    await asyncio.get_running_loop().run_in_executor(None, started.wait, 5)
    seen["during"] = eng.has_active_requests()
    release.set()
    assert await task == 7
    await asyncio.sleep(0.05)
    assert seen["during"] is True
    assert eng.has_active_requests() is False


@pytest.mark.asyncio
async def test_cancelled_waiter_does_not_release_a_still_running_closure():
    eng = _Eng()
    started, release = threading.Event(), threading.Event()

    def work():
        started.set()
        release.wait(5)

    task = asyncio.ensure_future(eng.run_on_mlx(work))
    await asyncio.get_running_loop().run_in_executor(None, started.wait, 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert eng.has_active_requests() is True  # the closure is still on the thread
    release.set()
    for _ in range(100):
        if not eng.has_active_requests():
            break
        await asyncio.sleep(0.02)
    assert eng.has_active_requests() is False


@pytest.mark.asyncio
async def test_object_without_a_gate_uses_the_bare_executor():
    assert await engine_run_on_mlx(object(), lambda: 3) == 3


@pytest.mark.asyncio
async def test_run_engine_work_admits_through_the_ledger_and_counts_busy():
    """One engine-side seam: the ledger lease is held (GPU-busy) while the closure runs, the engine is held
    against unload, and an engine-less object still runs."""
    from yunshu_engine.engine_work import run_engine_work
    from yunshu_engine.memory_ledger import get_ledger

    eng = _Eng()
    started, release = threading.Event(), threading.Event()

    def work():
        started.set()
        release.wait(5)
        return 11

    task = asyncio.ensure_future(run_engine_work(eng, work, workspace=1024))
    await asyncio.get_running_loop().run_in_executor(None, started.wait, 5)
    led = get_ledger()
    assert eng.has_active_requests() and led.busy()
    release.set()
    assert await task == 11
    await asyncio.sleep(0.05)
    assert not eng.has_active_requests()
    assert await run_engine_work(object(), lambda: 3) == 3


@pytest.mark.asyncio
async def test_llm_engine_run_on_mlx_is_ledger_admitted():
    from yunshu_engine import active_tracking
    from yunshu_engine.engine import Engine

    eng = Engine.__new__(Engine)
    eng._active_count = 0
    eng._lease_holders = {}
    eng._lease_seq = 0
    import threading as _t

    eng._active_count_lock = _t.RLock()
    seen = []

    real = active_tracking._admitted

    import contextlib

    @contextlib.asynccontextmanager
    async def spy(engine, estimate):
        seen.append(estimate)
        async with real(engine, estimate):
            yield

    active_tracking._admitted = spy
    try:
        assert await eng.run_on_mlx(lambda: 5, workspace=2048) == 5
    finally:
        active_tracking._admitted = real
    assert seen == [2048]
