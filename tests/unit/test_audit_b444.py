"""A row whose cache cannot roll back drops its drafter, so no hidden states are tapped or kept for it."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

from yunshu_engine import fallbacks  # noqa: E402
from yunshu_engine.round_driver.driver import RoundDriver  # noqa: E402


def test_the_drafter_is_dropped_and_counted():
    ngram = SimpleNamespace(
        lone_only=False, needs_target_cache=False, k=4, name="dflash"
    )
    row = SimpleNamespace(ngram=ngram, force=None, copy_run=False, cache=None)
    driver = SimpleNamespace(
        copy_rows=None,
        batch=SimpleNamespace(rows=[row], can_trim=lambda n, r: False),
        _ngram_untrimmable_logged=False,
    )
    before = fallbacks.counts().get("spec_cache_cannot_trim", {}).get("count", 0)
    assert RoundDriver._ngram_window(driver, row) == []
    assert row.ngram is None
    assert fallbacks.counts()["spec_cache_cannot_trim"]["count"] == before + 1
