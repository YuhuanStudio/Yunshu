"""B1 slice 2: the NAX lane tail / split / narrow eligibility rules moved behind kernels.select answer exactly as the predicates they replaced
(reference copies below), and every decline is counted."""

from __future__ import annotations

import itertools

import pytest

from yunshu_engine import engagement
from yunshu_engine.kernels import nax_prefill

MS = (
    0,
    1,
    4,
    64,
    128,
    256,
    512,
    513,
    532,
    639,
    640,
    1000,
    1024,
    2048,
    2049,
    4096,
    8192,
    8193,
)
KS = (0, 32, 64, 96, 128, 4096, 5120)
NS = (0, 8, 15, 64, 128, 255, 256, 320, 5120, 99_968, 100_032)
QS = tuple(itertools.product((1, 2, 4, 8), (16, 32, 64, 128)))


def _ref_atom(m, k, n, bits, group, tiled, on):
    return bool(
        on
        and 512 < m <= 8192
        and m % 128 == 0
        and k % 64 == 0
        and 256 <= n < 100_000
        and n % 64 == 0
        and bits in (2, 3, 4, 5, 6, 8)
        and group == 64
        and tiled
    )


def _ref_tail(m, k, n, bits, group, tiled, on):
    return 512 < m <= 2048 and _ref_atom(
        ((m + 127) // 128) * 128, k, n, bits, group, tiled, on
    )


def _ref_split(m, k, n, bits, group, tiled, on):
    return 0 < m <= 8192 and _ref_atom(640, k, n, bits, group, tiled, on)


def _ref_narrow(m, k, n, bits, group, on):
    return bool(
        on
        and 512 < m <= 8192
        and m % 128 == 0
        and k % 64 == 0
        and 0 < n < 256
        and bits in (2, 3, 4, 5, 6, 8)
        and group == 64
    )


@pytest.mark.parametrize("on", [True, False])
def test_lane_rules_equal_the_predicates_they_replaced(monkeypatch, on):
    monkeypatch.setattr(nax_prefill, "_enabled", on)
    for m, k, n, (bits, group) in itertools.product(MS, KS, NS, QS):
        assert nax_prefill.narrow_eligible(m, k, n, bits, group) == _ref_narrow(
            m, k, n, bits, group, on
        )
        for tiled in (True, False):
            assert nax_prefill.tail_eligible(m, k, n, bits, group, tiled) == _ref_tail(
                m, k, n, bits, group, tiled, on
            )
            assert nax_prefill.split_eligible(
                m, k, n, bits, group, tiled
            ) == _ref_split(m, k, n, bits, group, tiled, on)


def test_lane_declines_are_counted_with_their_reason(monkeypatch):
    monkeypatch.setattr(nax_prefill, "_enabled", True)
    engagement.reset()
    assert not nax_prefill.tail_eligible(100, 64, 320, 4, 64, True)  # not a tail
    assert not nax_prefill.split_eligible(9000, 64, 320, 4, 64, True)
    assert not nax_prefill.narrow_eligible(640, 64, 300, 4, 64)  # n not narrow
    snap = engagement.snapshot()
    for name in (
        "select.decline.nax.lane.tail.tail-rows",
        "select.decline.nax.lane.split.split-rows",
        "select.decline.nax.lane.narrow.n-range",
    ):
        assert snap[name]["count"] == 1, name
