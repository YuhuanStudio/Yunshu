"""Acceptance- and cost-adaptive window depth (``allocate.window_depth``): argmax_k E(k) / ms(k + 1)."""

from __future__ import annotations

from yunshu_engine.round_driver.allocate import WindowCost, window_depth


def curve(ms) -> WindowCost:
    c = WindowCost()
    for t in range(1, 9):
        c.observe(t, ms(t))
    return c


def cheap(t):
    return 10.0 + 0.3 * (t - 1)  # a dense model: extra positions are nearly free


def moe(t):
    return 15.8 + 11.0 * t  # DeepSeek-like: ~0.4 of a one-token step per extra position


def test_depth_rises_with_acceptance_on_a_cheap_window():
    depths = [window_depth([p] * 8, curve(cheap), 8) for p in (0.1, 0.4, 0.7, 0.95)]
    assert depths == sorted(depths) and depths[0] < depths[-1] == 8


def test_depth_rises_with_acceptance_on_a_moe_window():
    depths = [window_depth([p] * 8, curve(moe), 8) for p in (0.2, 0.5, 0.8, 0.95)]
    assert depths == sorted(depths) and depths[0] == 0 and depths[-1] > depths[0]


def test_a_moe_window_needs_more_acceptance_than_a_cheap_one():
    assert window_depth([0.3] * 8, curve(cheap), 8) > 0
    assert window_depth([0.3] * 8, curve(moe), 8) == 0


def test_break_even_is_sum_p_over_cost_ratio():
    c = curve(moe)
    ratio = (
        c(2) / c(1) - 1
    )  # 0.4 of a one-token step per extra position: depth 1 pays above this
    assert window_depth([ratio - 0.02] * 8, c, 1) == 0
    assert window_depth([ratio + 0.02] * 8, c, 1) == 1


def test_never_exceeds_room_and_zero_room_is_plain():
    for room in (0, 1, 3):
        assert window_depth([1.0] * 8, curve(cheap), room) <= room
    assert window_depth([1.0] * 8, curve(cheap), 0) == 0


def test_unmeasured_slope_explores_at_full_room():
    c = WindowCost()
    c.observe(1, 20.0)
    assert not c.explored and window_depth([0.5] * 8, c, 5) == 5


def test_measured_slope_beats_the_prior_a_cheap_prior_would_draft_deep():
    steep = curve(moe)
    # a 3% slope prior would put ms(6) at 1.15x ms(1) and draft 5 at 40% acceptance; the measurement says no
    assert window_depth([0.4] * 8, steep, 5) < 5


def test_hysteresis_keeps_the_current_depth_within_five_percent():
    c = curve(cheap)
    rates = [0.6] * 8
    best = window_depth(rates, c, 8)
    other = best - 1
    assert window_depth(rates, c, 8, current=other, hysteresis=1.0) == other
    assert window_depth(rates, c, 8, current=other, hysteresis=0.0) == best


def test_window_cost_interpolates_extrapolates_and_stays_monotone():
    c = WindowCost()
    c.observe(1, 20.0)
    c.observe(5, 60.0)
    assert c(3) == 40.0 and c(7) == 80.0
    c.observe(3, 90.0)  # a longer window cannot be cheaper than a shorter one
    assert c.points[5] >= c.points[3]
