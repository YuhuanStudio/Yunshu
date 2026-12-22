"""A Flash-Next segment that stays eager is counted as a fallback."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

from yunshu_engine import fallbacks  # noqa: E402
from yunshu_engine.arch.qwen4 import flashnext  # noqa: E402


def test_a_declining_segment_is_counted():
    owner = SimpleNamespace()
    before = fallbacks.counts().get("qwen4_segment_eager", {}).get("count", 0)
    assert (
        flashnext._segment(owner, "audit", lambda: lambda *a: None, (), (0, 0, 0))
        is None
    )
    assert fallbacks.counts()["qwen4_segment_eager"]["count"] == before + 1
