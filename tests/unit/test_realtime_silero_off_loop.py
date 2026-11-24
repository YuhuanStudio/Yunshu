"""Silero VAD (model load + MLX feed) runs on the MLX executor thread, not the event loop.

The first append downloaded/initialised the model synchronously on the loop (stalling every
other session and request) and each feed ran MLX evals there while generation ran on the
dedicated MLX thread (the executor docstring: all MLX work must be serialized on one thread).
"""

from __future__ import annotations

import struct
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from tests.support.gateway_registry import registry
from yunshu_gateway.realtime import session as rt
from yunshu_gateway.realtime import vad


class _Cfg:
    chunk_size = 512


class _Branch:
    config = _Cfg()


class _Model:
    def __init__(self, seen):
        self.seen = seen

    def _branch(self, rate):
        return _Branch()

    def feed(self, samples, state, rate):
        self.seen["feed"] = threading.current_thread().name
        return np.array([0.9]), (state or 0) + 1


@pytest.mark.asyncio
async def test_silero_load_and_feed_run_on_the_mlx_thread(monkeypatch):
    monkeypatch.setenv("YUNSHU_REALTIME_VAD", "silero")
    seen: dict = {}
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fake-mlx")
    from yunshu_engine import mlx_executor

    monkeypatch.setattr(mlx_executor, "get_mlx_executor", lambda: pool)

    def _load():
        seen["load"] = threading.current_thread().name
        return _Model(seen)

    monkeypatch.setattr(vad, "_get_silero_vad", _load)
    ws = MagicMock()
    ws.send_json = AsyncMock()
    s = rt.RealtimeSession(ws, registry())
    s.session.turn_detection = {"type": "server_vad", "threshold": 0.5}
    pcm = struct.pack("<24000h", *([9000] * 24000))
    try:
        await s._run_vad(pcm)
    finally:
        pool.shutdown()
    assert seen["load"].startswith("fake-mlx")
    assert seen["feed"].startswith("fake-mlx")
    assert s._vad_speaking is True
