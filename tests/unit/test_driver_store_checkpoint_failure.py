"""A failing APC checkpoint store in the layer-major (snapshot) path is counted, not an UnboundLocalError: a local
``from .. import fallbacks`` further down made ``fallbacks`` local to the whole method, so the earlier
``fallbacks.record`` raised instead of recording."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("mlx.core")

from yunshu_engine import fallbacks  # noqa: E402
from yunshu_engine.round_driver.driver import RoundDriver  # noqa: E402


class _BrokenAPC:
    def store_checkpoint(self, *a, **k):
        raise RuntimeError("disk gone")


def test_snapshot_store_failure_is_recorded():
    before = fallbacks.counts().get("apc_store_failed", {}).get("count", 0)
    row = SimpleNamespace(
        req=SimpleNamespace(cache_store=True, ids=list(range(16))),
        apc=_BrokenAPC(),
        cache=[object()],
        mtp_cache=None,
        salt=b"",
    )
    me = SimpleNamespace(
        recovery=SimpleNamespace(saw=lambda exc: None),
        _store_window=lambda r, e: None,
        layer=SimpleNamespace(apc_view=lambda c: c),
        _deferred_apcs=[],
    )
    RoundDriver._store_checkpoint(me, row, 8, snap=([object()], []))
    assert fallbacks.counts()["apc_store_failed"]["count"] == before + 1
