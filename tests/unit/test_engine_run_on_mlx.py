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
