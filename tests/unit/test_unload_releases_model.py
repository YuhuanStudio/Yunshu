"""``unload_model`` must not itself keep the model alive while it waits for the memory to come back.

The unload read the engine's ``_model`` and LoRA manager into locals and then polled Metal for the memory to drop,
so every unload ran the whole settle barrier, logged ``settled: False`` and cleared the allocator cache too early.
"""

from __future__ import annotations

import asyncio
import gc
import weakref

import pytest

pytest.importorskip("mlx.core")

from yunshu_engine import model_manager as mm


class _Model:
    pass


class _Lora:
    def __init__(self):
        self._adapters = {}

    def set_memory_callback(self, cb):
        pass


class _Engine:
    def __init__(self):
        self._model = _Model()
        self._lora_manager = _Lora()

    def has_active_requests(self):
        return False

    async def stop(self):
        self._model = None
        self._lora_manager = None


def test_model_is_dead_at_the_first_settle_poll(monkeypatch, caplog):
    manager = mm.ModelManager()
    manager.register_model(
        "m", "/nonexistent", estimated_bytes=8 << 30, model_type=mm.ModelType.LLM
    )
    engine = _Engine()
    model, lora = weakref.ref(engine._model), weakref.ref(engine._lora_manager)
    entry = manager.get_entry("m")
    entry.engine, entry.is_loaded = engine, True
    del engine
    polls: list[tuple[bool, bool]] = []

    def active() -> int:
        gc.collect()
        polls.append((model() is not None, lora() is not None))
        return 8 << 30 if model() is not None else 0

    monkeypatch.setattr(mm.mx, "get_active_memory", active)
    with caplog.at_level("INFO", logger=mm.logger.name):
        assert asyncio.run(manager.unload_model("m"))
    # poll 0 is the reading before the unload; poll 1 is the settle barrier's first
    assert polls[0] == (True, True)
    assert polls[1] == (False, False)
    assert "freed: 8.0GB, settled: True" in caplog.text


@pytest.mark.parametrize(("others", "settled"), [(False, True), (True, False)])
def test_a_model_estimated_above_what_it_held_has_settled_when_nothing_is_left(
    monkeypatch, caplog, others, settled
):
    """MiniCPM-o 5.5 (12-31): 21 GiB on disk, estimated 23, 20.8 held and all of it given back, logged "settled:
    False" after the whole barrier. Beside another model the estimate is all there is to go by."""
    manager = mm.ModelManager()
    for name in ("m", "other"):
        manager.register_model(
            name, "/nonexistent", estimated_bytes=23 << 30, model_type=mm.ModelType.LLM
        )
    entry = manager.get_entry("m")
    entry.engine, entry.is_loaded = _Engine(), True
    manager.get_entry("other").is_loaded = others
    held = iter([20 << 30])
    monkeypatch.setattr(mm.mx, "get_active_memory", lambda: next(held, 0))

    async def at_once(_delay):
        return None

    monkeypatch.setattr(mm.asyncio, "sleep", at_once)
    with caplog.at_level("INFO", logger=mm.logger.name):
        assert asyncio.run(manager.unload_model("m"))
    assert f"freed: 20.0GB, settled: {settled}" in caplog.text


def test_an_unload_beside_another_model_waits_for_what_the_load_added(
    monkeypatch, caplog
):
    """Production, 12-31: Qwen4 pinned, MiniCPM-o 5.5 unloaded. The barrier waited for the file size x 1.10."""
    manager = mm.ModelManager()
    for name in ("m", "pinned"):
        manager.register_model(
            name, "/nonexistent", estimated_bytes=23 << 30, model_type=mm.ModelType.LLM
        )
    manager.get_entry("pinned").is_loaded = True
    active = [40 << 30]

    async def load(entry, config):
        active[0] += 20 << 30
        return _Engine()

    async def at_once(_delay):
        return None

    monkeypatch.setattr(mm.mx, "get_active_memory", lambda: active[0])
    monkeypatch.setattr(manager, "_create_and_load_engine", load)

    async def run() -> None:
        engine = await manager.get_engine("m")

        async def stop():
            active[0] -= 20 << 30
            engine._model = engine._lora_manager = None

        engine.stop = stop
        monkeypatch.setattr(mm.asyncio, "sleep", at_once)
        assert await manager.unload_model("m")

    with caplog.at_level("INFO", logger=mm.logger.name):
        asyncio.run(run())
    assert manager.get_entry("m").held_bytes == 20 << 30
    assert "freed: 20.0GB, settled: True" in caplog.text
