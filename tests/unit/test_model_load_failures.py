"""A load that is cancelled or fails after the engine was built leaves no state behind (engine audit 1, 2, 3, 6, 7)."""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

pytest.importorskip("mlx.core")


def _manager(monkeypatch):
    from yunshu_engine.model_manager import ModelManager

    manager = ModelManager()
    manager.register_model("m", "/missing", estimated_bytes=1000)
    monkeypatch.setattr(manager, "_get_mlx_executor", lambda: None)
    return manager


def test_a_cancelled_load_does_not_leave_the_entry_loading(monkeypatch):
    async def run():
        manager = _manager(monkeypatch)
        started = asyncio.Event()

        async def create(*args):
            started.set()
            await asyncio.sleep(60)

        monkeypatch.setattr(manager, "_create_and_load_engine", create)
        task = asyncio.create_task(manager.get_engine("m"))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        entry = manager.get_entry("m")
        assert not entry.is_loading and not entry.is_loaded
        assert not manager._loading_events
        # a later request loads instead of "already being loaded"
        engine = SimpleNamespace(stop=AsyncMock())

        async def ok(*args):
            return engine

        monkeypatch.setattr(manager, "_create_and_load_engine", ok)
        assert await manager.get_engine("m") is engine

    asyncio.run(run())


def test_a_failure_after_the_load_stops_the_engine_and_gives_the_counter_back(
    monkeypatch,
):
    async def run():
        manager = _manager(monkeypatch)
        engine = SimpleNamespace(stop=AsyncMock())

        async def create(*args):
            return engine

        async def pressure(*args, **kwargs):
            raise RuntimeError("memory pressure check failed")

        monkeypatch.setattr(manager, "_create_and_load_engine", create)
        monkeypatch.setattr(manager, "_check_post_load_memory_pressure", pressure)
        with pytest.raises(RuntimeError, match="memory pressure"):
            await manager.get_engine("m")
        engine.stop.assert_awaited_once()
        entry = manager.get_entry("m")
        assert not entry.is_loading and not entry.is_loaded and entry.engine is None
        assert manager.used_bytes() == 0

    asyncio.run(run())


def test_a_shutdown_during_a_load_stops_the_engine_that_finishes(monkeypatch):
    async def run():
        manager = _manager(monkeypatch)
        started, finish = asyncio.Event(), asyncio.Event()
        engine = SimpleNamespace(stop=AsyncMock())

        async def create(*args):
            started.set()
            await finish.wait()
            return engine

        monkeypatch.setattr(manager, "_create_and_load_engine", create)
        loader = asyncio.create_task(manager.get_engine("m"))
        await started.wait()
        await manager.shutdown()
        finish.set()
        with pytest.raises(RuntimeError):
            await loader
        engine.stop.assert_awaited_once()
        assert not manager.get_entry("m").is_loaded

    asyncio.run(run())


def test_check_ttl_reports_only_the_models_it_unloaded(monkeypatch):
    async def run():
        manager = _manager(monkeypatch)
        entry = manager.get_entry("m")
        entry.is_loaded = True
        entry.engine = SimpleNamespace(
            has_active_requests=lambda: True, stop=AsyncMock()
        )
        entry.last_access = 0.0
        monkeypatch.setattr(manager, "effective_keep_alive", lambda e: 1)
        assert (
            await manager.check_ttl() == []
        )  # the unload was refused: a leased engine
        assert entry.is_loaded

    asyncio.run(run())


def test_a_cancelled_or_failed_engine_start_releases_the_half_built_engine():
    from yunshu_engine.engine import Engine

    async def run(cancel: bool):
        eng = Engine("/missing", text_mode=True)
        stopped = asyncio.Event()
        in_load = threading.Event()
        release = threading.Event()

        def load():
            eng._model = object()  # what a load builds before it fails
            if cancel:
                in_load.set()
                release.wait(30)  # the load thread is held until the cancel has happened
                return
            raise RuntimeError("load failed after the model was assigned")

        async def stop():
            stopped.set()

        eng.load = load
        eng.stop = stop
        if cancel:
            task = asyncio.create_task(eng.start())
            try:
                # cancel only once the load really is in progress (no timed guess)
                assert await asyncio.get_running_loop().run_in_executor(
                    None, in_load.wait, 10
                )
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            finally:
                release.set()
        else:
            with pytest.raises(RuntimeError):
                await eng.start()
        await asyncio.wait_for(stopped.wait(), 3)

    asyncio.run(run(False))
    asyncio.run(run(True))
