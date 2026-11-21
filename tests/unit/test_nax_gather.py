"""CPU checks of the fixed-tile NAX expert gather: header extraction, literals, offsets, eligibility."""

from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")

from yunshu_engine.kernels import nax_gather, nax_prefill  # noqa: E402


def _header_or_skip() -> str:
    try:
        return nax_prefill.header()
    except Exception:  # no matching MLX install on this machine
        pytest.skip("MLX header unavailable")


def test_body_has_no_function_constants_left():
    _header_or_skip()
    body = nax_gather.kernel_body()
    assert "align_N" not in body and "align_K" not in body
    assert "ALIGN_N" in body and "ALIGN_K" in body
    assert "dims[0]" in body and "schedule_row_tile" in body


def test_body_is_balanced():
    _header_or_skip()
    body = nax_gather.kernel_body()
    assert body.count("{") == body.count("}")


def test_offsets_of_counts_rows_before_each_expert():
    idx = mx.array([0, 0, 2, 2, 2, 5], dtype=mx.uint32)
    assert nax_gather.offsets_of(idx, 7).tolist() == [0, 2, 2, 5, 5, 5, 6]


def test_tile_is_independent_of_rows():
    assert nax_gather.tile_for(512, 2048, 2, 64) == nax_gather.tile_for(
        512, 2048, 2, 64
    )
    import inspect

    assert "rows" not in inspect.signature(nax_gather.tile_for).parameters


def test_eligibility_rejects_odd_shapes(monkeypatch):
    monkeypatch.setattr(nax_prefill, "enabled", lambda: True)
    assert nax_gather.eligible(100, 2048, 512, 2, 64)
    assert not nax_gather.eligible(100, 2000, 512, 2, 64)
    assert not nax_gather.eligible(100, 2048, 512, 7, 64)
    assert not nax_gather.eligible(0, 2048, 512, 2, 64)


def _fake_switch():
    class QuantizedSwitchLinear(dict):
        mode = "affine"
        bits, group_size = 2, 64
        calls = 0

        def __call__(self, x, indices, sorted_indices=False):
            type(self).calls += 1
            return "stock"

    return QuantizedSwitchLinear


def test_install_swaps_by_name_and_is_idempotent():
    cls = _fake_switch()
    m = cls()
    assert nax_gather.install([("a", m), ("b", object())]) == {"nax_gather": 1}
    swapped = type(m)
    assert issubclass(swapped, cls) and swapped is not cls
    nax_gather.install([("a", m)])
    assert issubclass(type(m), cls)


def test_outside_prefill_or_unsorted_is_the_stock_call(monkeypatch):
    from yunshu_engine.kernels import gdn_prefill

    cls = _fake_switch()
    m = cls()
    nax_gather.install([("a", m)])
    monkeypatch.setattr(gdn_prefill, "split_enabled", lambda: True)
    monkeypatch.setattr(gdn_prefill, "in_prefill", lambda: False)
    assert m(mx.zeros((4, 1, 64)), mx.zeros((4,), dtype=mx.uint32), True) == "stock"
    monkeypatch.setattr(gdn_prefill, "in_prefill", lambda: True)
    assert m(mx.zeros((4, 1, 64)), mx.zeros((4,), dtype=mx.uint32), False) == "stock"


def test_constant_address_space_overload_of_schedule_row_tile():
    """Fewer than 8 experts: metal_kernel passes ``offsets`` as ``constant``; MLX main's helper takes ``device``."""
    _header_or_skip()
    text = nax_gather.kernel_header()
    if "schedule_row_tile" not in text:
        pytest.skip("installed MLX has no schedule_row_tile")
    assert text.count("METAL_FUNC bool schedule_row_tile(") == 1
    assert "const constant int32_t* offsets" in text


def test_fixed_path_only_below_the_stock_tiled_kernel():
    # 512 experts: MLX's sorted gather tiles from 4 rows per expert (2048 rows); below it the vector kernel varies per row count
    assert nax_gather.stock_is_fixed(2048, 512)
    assert nax_gather.stock_is_fixed(20480, 512)
    assert not nax_gather.stock_is_fixed(2047, 512)
    assert not nax_gather.stock_is_fixed(640, 512)
