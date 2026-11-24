"""``kernels.arming``: the installed state, its setters, the scoped override semantics, and that the readers go through it.

No MLX for the semantics tests; the reader tests import ``blocks.linear`` (MLX) and run on the M3 helper.
"""

from __future__ import annotations

import contextvars

import pytest

from tests.support.split_plans import NO_SPLIT
from yunshu_engine import arithmetic_id
from yunshu_engine.kernels import arming


@pytest.fixture
def base(monkeypatch):
    """Nothing armed, restored after the test (the state is process-level)."""
    monkeypatch.setattr(arming, "_state", arming.Arming())
    return arming


def test_without_a_scope_the_installed_values_are_read_live(base):
    assert arming.current() == arming.Arming(0, False, False)
    arming.install(stock_rows=512)
    assert arming.stock_rows() == 512 and arming.current().stock_rows == 512


def test_a_scope_overrides_only_its_fields_and_restores_on_exit(base):
    arming.install(stock_rows=512, sum_policy=True)
    with arming.scoped(sum_reuse=True):
        assert arming.sum_reuse() is True
        assert arming.stock_rows() == 512 and arming.sum_policy() is True
    assert arming.sum_reuse() is False


def test_scopes_nest_and_unwind_in_order(base):
    with arming.scoped(stock_rows=32):
        with arming.scoped(stock_rows=128, sum_reuse=True):
            assert (arming.stock_rows(), arming.sum_reuse()) == (128, True)
        assert (arming.stock_rows(), arming.sum_reuse()) == (32, False)
    assert arming.stock_rows() == 0


def test_an_inner_scope_keeps_the_outer_scopes_other_fields(base):
    with arming.scoped(stock_rows=32):
        with arming.scoped(sum_reuse=True):
            assert (arming.stock_rows(), arming.sum_reuse()) == (32, True)


def test_an_exception_in_the_body_still_restores(base):
    with pytest.raises(RuntimeError):
        with arming.scoped(sum_reuse=True):
            raise RuntimeError("x")
    assert arming.sum_reuse() is False


def test_a_scope_is_invisible_to_another_context(base):
    seen = []
    with arming.scoped(stock_rows=64):
        contextvars.Context().run(lambda: seen.append(arming.stock_rows()))
    assert seen == [0]


def test_an_unknown_field_is_refused_by_scoped_and_install(base):
    with pytest.raises(TypeError, match="unknown arming field"):
        with arming.scoped(stock_row=1):
            pass
    with pytest.raises(TypeError, match="unknown arming field"):
        arming.install(stock_row=1)


def test_the_snapshot_includes_the_scope(base):
    arming.install(sum_policy=True)
    with arming.scoped(stock_rows=16, sum_reuse=True) as seen:
        assert seen == arming.Arming(16, True, True)
        assert arming.current() == arming.Arming(16, True, True)


def test_set_stock_rows_clamps_at_zero_and_reset_clears_everything(base):
    arming.set_stock_rows(-5)
    assert arming.stock_rows() == 0
    arming.set_stock_rows(512)
    arming.configure_sum_policy(True)
    arming.reset()
    assert arming.current() == arming.Arming()


def test_configure_sum_policy_turns_reuse_off_until_a_scope_asks_for_it(base):
    arming.configure_sum_policy(True)
    arming.install(sum_reuse=True)
    arming.configure_sum_policy(True)
    assert arming.sum_policy() is True and arming.sum_reuse() is False


def test_the_linear_module_keeps_no_armed_state_and_reads_through_arming(monkeypatch):
    pytest.importorskip("mlx.core")
    from tests.support.arming_util import arm
    from yunshu_engine.blocks import linear

    for name in (
        "STOCK_ROWS",
        "_SUM_POLICY",
        "_SUM_REUSE",
        "set_stock_rows",
        "set_sum_context",
        "sum_reuse_enabled",
    ):
        assert not hasattr(linear, name), name
    arm(monkeypatch, stock_rows=512, sum_reuse=True)
    assert "stock-qmm" in arithmetic_id.linear_id(NO_SPLIT)
    with arming.scoped(stock_rows=0):
        assert "stock-qmm" not in arithmetic_id.linear_id(NO_SPLIT)
    assert "stock-qmm" in arithmetic_id.linear_id(NO_SPLIT)


def test_no_process_global_per_request_arming_setter_remains():
    """Per-request arming goes through ``scoped``; the old prompt-length setter (and its only caller) are gone."""
    assert not hasattr(arming, "set_sum_context")
    assert not hasattr(arming, "SUM_REUSE_MIN_IDS")
    from yunshu_engine.arch.qwen35 import mtp_lane

    assert not hasattr(mtp_lane, "set_context")
    assert "context" not in mtp_lane._STATE
