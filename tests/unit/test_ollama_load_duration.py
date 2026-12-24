"""``/api/embed`` says how long a cold model took to load (B-296)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from yunshu_gateway.routers.ollama import _load_if_cold


class _Registry:
    def __init__(self, loaded):
        self.loaded = loaded
        self.model_manager = SimpleNamespace(
            get_entry=lambda _id: SimpleNamespace(is_loaded=self.loaded)
        )

    def canonical_id(self, model):
        return model

    async def get_engine_for_model(self, model):
        await asyncio.sleep(0.02)
        self.loaded = True


async def test_a_cold_model_is_timed_and_a_loaded_one_is_zero():
    registry = _Registry(loaded=False)
    assert await _load_if_cold(registry, "m") >= 10_000_000
    assert await _load_if_cold(registry, "m") == 0
    assert await _load_if_cold(SimpleNamespace(model_manager=None), "m") == 0


async def test_a_load_that_fails_is_not_tried_again_by_the_inner_call():
    """(H98 R6) The refusal is the reply: the embeddings call must not wait for room once more."""

    class Full(_Registry):
        async def get_engine_for_model(self, model):
            raise MemoryError("no room")

    with pytest.raises(MemoryError):
        await _load_if_cold(Full(loaded=False), "m")
