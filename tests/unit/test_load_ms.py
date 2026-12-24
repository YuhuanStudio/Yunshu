"""A request that had to load its model reports how long that took (B-296)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

from yunshu_engine.request_tracker import current_request_info
from yunshu_gateway.registry import EngineRegistry
from yunshu_gateway.x_yunshu import RequestInfo, build_stats


class _Manager:
    loaded = False

    def resolve_model_id(self, model):
        return model

    def get_entry(self, model):
        return SimpleNamespace(is_loaded=self.loaded)

    async def get_engine(self, model):
        await asyncio.sleep(0.02)
        self.loaded = True
        return SimpleNamespace(is_running=True)


async def test_load_ms_is_set_for_a_cold_model_only(monkeypatch):
    registry = EngineRegistry.__new__(EngineRegistry)
    registry.model_manager = _Manager()
    registry._start_lock = None

    async def stats():
        info = RequestInfo("r", "POST", "/v1/chat/completions")
        token = current_request_info.set(info)
        try:
            await registry.get_engine_for_model("m")
        finally:
            current_request_info.reset(token)
        return build_stats(info)

    cold = await stats()
    assert cold["load_ms"] >= 10
    assert "load_ms" not in await stats()
