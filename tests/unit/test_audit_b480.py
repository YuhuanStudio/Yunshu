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


def test_a_step_is_split_into_batches_the_plans_take():
    from yunshu_engine.arch.qwen4.kernels import qsa_score_slots

    assert flashnext._MAX_PLANNED_ROWS == qsa_score_slots.MAX_SLOTS
    flat, picture = mx.zeros((1, 1)), mx.zeros((3, 1, 1))
    assert flashnext._row_batches([1] * 12, [flat] * 12) == [list(range(12))]
    assert flashnext._row_batches([2] * 13, [flat] * 13) == [
        list(range(6)),
        list(range(6, 13)),
    ]
    assert [len(b) for b in flashnext._row_batches([1] * 16, [flat] * 16)] == [8, 8]
    # one picture row no longer keeps the text rows off the plans
    assert flashnext._row_batches([2, 2, 2], [flat, picture, flat]) == [[0, 2], [1]]
    # a window wider than the plans take is not cut into several projections
    assert flashnext._row_batches([4] * 13, [flat] * 13) == [list(range(13))]


def test_dense_plan_is_not_a_fallback(monkeypatch):
    from yunshu_engine.arch.qwen4.kernels import qsa_fused_select as select

    def dense(*args):
        select._plan_decline("all dense")
        return None

    monkeypatch.setattr(select, "plan_rows_selection", dense)
    before = fallbacks.counts().get("qwen4_qsa_unplanned", {}).get("count", 0)
    assert flashnext._rows_selection(None, None, [None, None], [], [], 1, {}) is None
    assert fallbacks.counts().get("qwen4_qsa_unplanned", {}).get("count", 0) == before
