"""MS-065: shape / dtype eligibility of the lockstep matmul, the lane slice limit and the tile prefill attention is a ``kernels.select`` rule."""

from __future__ import annotations

import pytest

pytest.importorskip("mlx.core")

from yunshu_engine import engagement  # noqa: E402
from yunshu_engine.kernels import attn_prefill, row_lockstep, select  # noqa: E402
from yunshu_engine.kernels.tensorfold import lane_qmm  # noqa: E402


def test_the_three_ops_are_registered_with_their_impls() -> None:
    assert select.impls("lockstep.rows_matmul") == ("rows",)
    assert select.impls("attn.prefill") == ("tile",)


def test_lockstep_rule_reasons_and_the_old_boolean() -> None:
    tm = row_lockstep.TM
    assert select.accepts("lockstep.rows_matmul", "rows", (tm * 4, 128), None, None)
    assert row_lockstep.supported(tm * 4, 128)
    assert not row_lockstep.supported(tm * 4, 64)
    assert not row_lockstep.supported(tm * 4 + 1, 128)
    assert not row_lockstep.supported(0, 128)
    assert engagement.cheap("select.decline.lockstep.rows_matmul.rows.k-tile")[0] >= 1


def test_attn_prefill_rule_declines_with_a_named_reason() -> None:
    import mlx.core as mx

    q, k = (1, 24, 2048, attn_prefill.BD), (1, 4, 8192, attn_prefill.BD)
    scale = attn_prefill._SCALE
    assert attn_prefill._rule((q, k), mx.bfloat16, scale, frozenset()) is None
    assert attn_prefill._rule((q, k), mx.float16, scale, frozenset()) == "dtype"
    assert (
        attn_prefill._rule(((2, *q[1:]), (2, *k[1:])), mx.bfloat16, scale, frozenset())
        == "batch"
    )
    assert (
        attn_prefill._rule(
            ((1, 24, 8, attn_prefill.BD), k), mx.bfloat16, scale, frozenset()
        )
        == "rows"
    )
    assert (
        attn_prefill._rule(
            ((1, 24, 8, attn_prefill.BD), k),
            mx.bfloat16,
            scale,
            frozenset(),
            split=True,
        )
        is None
    )


def test_lane_slice_rule_matches_the_limit() -> None:
    assert lane_qmm.slice_offset_ok(1024, 1024, 4)
    n_bad = lane_qmm.SLICE_OFFSET_LIMIT // 512 + 4096
    assert not lane_qmm.slice_offset_ok(n_bad, 4096, 4)
    assert lane_qmm.slice_offset_ok(n_bad, 4096, 4, tiled=True)
