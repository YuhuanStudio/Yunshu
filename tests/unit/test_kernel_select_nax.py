"""The three NAX eligibility rules moved behind kernels.select answer exactly as the predicates they replaced (reference copies below), and every
decline is counted."""

from __future__ import annotations

import itertools

import pytest

from yunshu_engine import engagement
from yunshu_engine.kernels import nax_gather, nax_prefill, nax_raw

MS = (0, 1, 4, 64, 128, 256, 512, 640, 1024, 2048, 8192, 8320)
KS = (0, 32, 64, 96, 128, 4096, 5120)
NS = (0, 8, 15, 16, 24, 64, 128, 255, 256, 320, 5120, 99_968, 100_032)
QS = tuple(itertools.product((1, 2, 4, 8, 16), (16, 32, 64, 128)))


def _ref_gather(rows, k, n, bits, group, on):
    return bool(
        on
        and rows > 0
        and bits in (2, 3, 4, 5, 6, 8)
        and group in (32, 64, 128)
        and k % 64 == 0
        and k % group == 0
        and n % 8 == 0
    )


def _ref_raw(m, k, n, bits, group, on):
    return bool(
        on
        and m > 0
        and bits in (2, 3, 4, 5, 6, 8)
        and group in (32, 64, 128)
        and k % 64 == 0
        and k % group == 0
        and n >= 16
        and n % 8 == 0
    )


def _ref_lane(m, k, n, bits, group, tiled, on):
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


@pytest.mark.parametrize("on", [True, False])
def test_rules_equal_the_predicates_they_replaced(monkeypatch, on):
    monkeypatch.setattr(nax_prefill, "_enabled", on)
    for m, k, n, (bits, group) in itertools.product(MS, KS, NS, QS):
        assert nax_gather.eligible(m, k, n, bits, group) == _ref_gather(
            m, k, n, bits, group, on
        )
        assert nax_raw.eligible(m, k, n, bits, group) == _ref_raw(
            m, k, n, bits, group, on
        )
        for tiled in (True, False):
            assert nax_prefill.eligible(m, k, n, bits, group, tiled) == _ref_lane(
                m, k, n, bits, group, tiled, on
            )


def test_a_decline_is_counted_with_its_reason(monkeypatch):
    monkeypatch.setattr(nax_prefill, "_enabled", True)
    engagement.reset()
    assert not nax_prefill.eligible(640, 64, 320, 4, 64, False)  # untiled weight
    assert not nax_prefill.eligible(640, 64, 320, 4, 32, True)  # group
    assert not nax_raw.eligible(64, 96, 320, 4, 64)  # K not a multiple of the K tile
    assert not nax_gather.eligible(0, 64, 320, 4, 64)
    snap = engagement.snapshot()
    for name in (
        "select.decline.nax.lane.atom.untiled",
        "select.decline.nax.lane.atom.group",
        "select.decline.nax.raw.tile.k-tile",
        "select.decline.nax.gather.tile.rows",
    ):
        assert snap[name]["count"] == 1, name
    monkeypatch.setattr(nax_prefill, "_enabled", False)
    assert not nax_raw.eligible(64, 64, 320, 4, 64)
    assert engagement.snapshot()["select.decline.nax.raw.tile.no-nax"]["count"] == 1
