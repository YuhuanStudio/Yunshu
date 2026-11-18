"""``kernels.arming``: the scoped override semantics, the base provider, and that the readers go through it.

No MLX for the semantics tests; the reader tests import ``blocks.linear`` (MLX) and run on the M3 helper.
"""

from __future__ import annotations

import contextvars

import pytest

from yunshu_engine.kernels import arming


@pytest.fixture
def base(monkeypatch):
    state = {"rows": 0, "policy": False, "reuse": False}
    monkeypatch.setattr(
        arming,
        "_base",
        lambda: arming.Arming(state["rows"], state["policy"], state["reuse"]),
    )
    return state


def test_without_a_scope_the_base_values_are_read_live(base):
    assert arming.current() == arming.Arming(0, False, False)
    base["rows"] = 512
    assert arming.stock_rows() == 512 and arming.current().stock_rows == 512


def test_a_scope_overrides_only_its_fields_and_restores_on_exit(base):
    base.update(rows=512, policy=True)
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


def test_an_unknown_field_is_refused(base):
    with pytest.raises(TypeError, match="unknown arming field"):
        with arming.scoped(stock_row=1):
            pass


def test_the_linear_module_registers_its_state_as_the_base(monkeypatch):
    pytest.importorskip("mlx.core")
    from yunshu_engine.blocks import linear

    monkeypatch.setattr(linear, "STOCK_ROWS", 512)
    monkeypatch.setattr(linear, "_SUM_REUSE", True)
    assert arming.current() == arming.Arming(512, linear._SUM_POLICY, True)
    assert linear.sum_reuse_enabled() is True
    with arming.scoped(sum_reuse=False, stock_rows=0):
        assert linear.sum_reuse_enabled() is False
        assert arming.stock_rows() == 0
        assert "stock-qmm" not in linear.prefill_kernel_id()
    assert linear.sum_reuse_enabled() is True


def test_an_inner_scope_keeps_the_outer_scopes_other_fields(base):
    with arming.scoped(stock_rows=32):
        with arming.scoped(sum_reuse=True):
            assert (arming.stock_rows(), arming.sum_reuse()) == (32, True)


def test_the_snapshot_includes_the_scope(base):
    base["policy"] = True
    with arming.scoped(stock_rows=16, sum_reuse=True) as seen:
        assert seen == arming.Arming(16, True, True)
        assert arming.current() == arming.Arming(16, True, True)
