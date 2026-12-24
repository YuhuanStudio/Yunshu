"""Unloading the last resident model restores every upstream patch; another resident model keeps them."""

from __future__ import annotations

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from yunshu_engine import model_manager as MM  # noqa: N812
from yunshu_engine.kernels import install_registry
from yunshu_engine.memory_ledger import get_ledger


def _manager(*loaded_ids):
    mgr = MM.ModelManager.__new__(MM.ModelManager)
    mgr._lock = asyncio.Lock()
    mgr._sync_lock = threading.RLock()
    mgr._loading_events = {}
    mgr._ledger = get_ledger()
    mgr._footprint_goal = None
    mgr._entries = {
        i: MM.ModelEntry(i, "/x", is_loaded=True, estimated_bytes=0) for i in loaded_ids
    }
    pool = ThreadPoolExecutor(1)
    mgr._get_mlx_executor = staticmethod(lambda: pool)
    return mgr


class _Engine:
    def has_active_requests(self):
        return False

    def stop(self):
        return None


@pytest.mark.parametrize(
    ("resident", "restored"), [(("a",), True), (("a", "b"), False)]
)
def test_restore_all_runs_only_when_no_model_is_left(monkeypatch, resident, restored):
    calls = []
    monkeypatch.setattr(install_registry, "restore_all", lambda: calls.append(1) or [])
    mgr = _manager(*resident)
    mgr._entries["a"].engine = _Engine()
    assert asyncio.run(mgr.unload_model("a")) is True
    assert bool(calls) is restored
