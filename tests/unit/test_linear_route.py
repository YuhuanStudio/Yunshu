"""``blocks.linear.linear_route`` picks the same kernel as the if/elif chain ``LaneLinear.__call__`` used to hold.

``_old_chain`` is that chain, frozen verbatim as the oracle (same predicates, same order). The grid covers every row
count boundary (one piece, an atom, a tail, the 8192 ceiling), narrow / wide / ordinary outputs, bits, group, tiling,
the split-invariant mode and the stock-rows mode. Every route must be reached so a dead branch cannot hide.
"""

from __future__ import annotations

import itertools

import pytest

pytest.importorskip("mlx.core")

from yunshu_engine.blocks import linear as linear_mod  # noqa: E402
from yunshu_engine.kernels import nax_prefill  # noqa: E402


def _old_chain(m, k, n, bits, group, tiled, split, stock_rows):
    narrow, piece = linear_mod.NARROW, linear_mod.PIECE
    if split:
        if n < narrow or n >= 100_000:
            if nax_prefill.narrow_eligible(m, k, n, bits, group):
                return "split_narrow_atom"
            if m <= piece:
                return "split_narrow_piece"
            return "split_narrow_lane"
        if not nax_prefill.split_eligible(m, k, n, bits, group, tiled):
            return "split_unqualified"
        if nax_prefill.eligible(m, k, n, bits, group, tiled):
            return "split_atom"
        return "split_tail"
    if (
        stock_rows
        and m > stock_rows
        and nax_prefill.narrow_eligible(m, k, n, bits, group)
    ):
        return "stock_narrow_atom"
    if (
        stock_rows
        and m > stock_rows
        and nax_prefill.eligible(m, k, n, bits, group, tiled)
    ):
        return "stock_atom"
    if (
        stock_rows
        and m > stock_rows
        and nax_prefill.tail_eligible(m, k, n, bits, group, tiled)
    ):
        return "stock_tail"
    if stock_rows and m > stock_rows and n >= narrow:
        return "stock_qmm"
    if m <= piece:
        return "lane_piece"
    return "lane_pieces"


ROWS = (
    1,
    8,
    64,
    127,
    128,
    129,
    512,
    513,
    532,
    639,
    640,
    641,
    1024,
    1500,
    2048,
    2049,
    4096,
    8191,
    8192,
    8193,
    20000,
)
SHAPES = (
    (5120, 128),
    (5120, 255),
    (5120, 256),
    (5120, 5120),
    (5120, 17408),
    (17408, 5120),
    (5120, 100_000),
    (5120, 248_320),
    (4096, 512),
    (5000, 512),
)
BITS = (4, 8, 3)
GROUPS = (64, 32)


def _grid():
    return itertools.product(
        ROWS, SHAPES, BITS, GROUPS, (True, False), (True, False), (0, 512)
    )


def test_the_route_function_equals_the_old_if_elif_chain(monkeypatch):
    monkeypatch.setattr(nax_prefill, "_enabled", True)
    seen = set()
    for m, (k, n), bits, group, tiled, split, stock in _grid():
        got = linear_mod.linear_route(
            m, k, n, bits, group, tiled, split=split, stock_rows=stock
        )
        want = _old_chain(m, k, n, bits, group, tiled, split, stock)
        assert got.value == want, (m, k, n, bits, group, tiled, split, stock)
        seen.add(got)
    assert seen == set(linear_mod.LinearRoute), set(linear_mod.LinearRoute) - seen


def test_a_device_without_nax_never_takes_a_nax_route(monkeypatch):
    monkeypatch.setattr(nax_prefill, "_enabled", False)
    for m, (k, n), bits, group, tiled, stock in itertools.product(
        ROWS, SHAPES, BITS, GROUPS, (True, False), (0, 512)
    ):
        route = linear_mod.linear_route(
            m, k, n, bits, group, tiled, split=False, stock_rows=stock
        )
        assert route.value in {"stock_qmm", "lane_piece", "lane_pieces"}, route
