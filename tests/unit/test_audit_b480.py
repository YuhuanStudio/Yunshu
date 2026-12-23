"""What the packed Qwen4 rows count as a step down to a slower path (B-480)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

from yunshu_engine import fallbacks  # noqa: E402
from yunshu_engine.arch.qwen4 import flashnext  # noqa: E402


def test_one_row_of_each_width_is_served_per_row_and_is_no_fallback():
    fwd = SimpleNamespace(_qsa_attention=lambda attention, w, c, p, m: c)
    before = dict(fallbacks.counts())
    got = flashnext.qsa_rows(
        fwd,
        None,
        mx.zeros((1, 3, 4)),
        [(0, 1), (1, 3)],
        ["a", "b"],
        [None, None],
        [None, None],
    )
    assert got == ["a", "b"]
    assert fallbacks.counts() == before


def test_dense_plan_is_not_a_fallback(monkeypatch):
    from yunshu_engine.arch.qwen4.kernels import qsa_fused_select as select

    def dense(*args):
        select._plan_decline("all dense")
        return None

    monkeypatch.setattr(select, "plan_rows_selection", dense)
    before = fallbacks.counts().get("qwen4_qsa_unplanned", {}).get("count", 0)
    assert flashnext._rows_selection(None, None, [None, None], [], [], 1, {}) is None
    assert fallbacks.counts().get("qwen4_qsa_unplanned", {}).get("count", 0) == before
