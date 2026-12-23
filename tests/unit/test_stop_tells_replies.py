"""A reply still running at the end of the shutdown drain ends with an error, not a cut connection."""

from __future__ import annotations

import asyncio

import pytest

pytest.importorskip("mlx.core")

from yunshu_engine import stop_budget
from yunshu_engine.engine import Engine
from yunshu_engine.exceptions import EngineStoppedError


def test_running_reply_is_told(monkeypatch):
    engine = Engine.__new__(Engine)
    closed = []

    async def forever(input_ids, **kw):
        try:
            while True:
                yield "a", 1, None, None
        finally:
            closed.append(True)

    engine._runner_events_impl = forever

    async def run() -> int:
        seen = 0
        stop_budget.reset()
        with pytest.raises(EngineStoppedError, match="shutting down"):
            async for _ in engine._runner_events([1, 2]):
                seen += 1
                if seen == 3:
                    stop_budget.begin()
                    monkeypatch.setattr(stop_budget, "drain_left", lambda: 0.0)
                assert seen < 10
        return seen

    try:
        assert asyncio.run(run()) == 3
        assert closed == [True]
    finally:
        stop_budget.reset()
