"""DepthTable: the draft depth follows the realized tokens per millisecond of each width."""

from yunshu_engine.depth_table import EXPLORE_EVERY, DepthTable


def _run(table, cap, rounds, tokens, ms):
    seen = []
    for _ in range(rounds):
        w = table.choose(cap)
        seen.append(w)
        table.record(w, tokens(w), ms(w))
    return seen


def test_a_text_that_lands_three_drafts_settles_on_depth_three():
    table = DepthTable()
    # 1 + min(w, 3) * 0.8 tokens a round, 10 + 2 w ms: the best width is 3 (7 costs more and lands no more)
    seen = _run(table, 7, 400, lambda w: 1 + 0.8 * min(w, 3), lambda w: 10.0 + 2 * w)
    assert table.best(7) == 3
    tail = seen[-100:]
    assert tail.count(3) >= 80  # exploration is a minority of the rounds
    assert set(tail) <= {2, 3, 4}


def test_plain_wins_when_drafting_does_not_pay():
    table = DepthTable()
    seen = _run(
        table, 1, 300, lambda w: 1 + 0.2 * w, lambda w: 21.0 if w == 0 else 47.0
    )
    assert table.best(1) == 0
    assert seen[-60:].count(0) >= 45


def test_the_ceiling_is_a_bound_and_a_deep_text_goes_deep():
    table = DepthTable()
    seen = _run(table, 7, 300, lambda w: 1 + 0.9 * w, lambda w: 10.0 + 1.0 * w)
    assert max(seen) <= 7 and table.best(7) == 7


def test_a_width_change_is_not_recorded_as_a_sample():
    table = DepthTable()
    table.record(3, 2.0, 10.0)  # the round that arrives at width 3
    assert table.stats == {}
    for _ in range(3):  # then the warm-up rounds of a lane width
        table.record(3, 2.0, 10.0)
    assert table.stats[3][2] == 1


def test_the_walk_climbs_while_the_rate_rises_and_reaches_the_middle_widths():
    table = DepthTable()
    # lands 0.9 a draft up to five drafts: 5 is best (7 and 4 are behind); the sweep tried 7, 0, 3, 1 only
    _run(table, 7, 400, lambda w: 1 + 0.9 * min(w, 5), lambda w: 10.0 + w)
    assert table.best(7) == 5


def test_a_new_request_reads_the_widths_again_and_the_old_rates_only_set_the_order():
    table = DepthTable()
    _run(table, 7, 300, lambda w: 1 + 0.9 * min(w, 5), lambda w: 10.0 + w)
    assert table.best(7) == 5
    table.restart()
    assert table.best(7) is None  # nothing is trusted until it is read again
    seen = _run(table, 7, 600, lambda w: 1 + 0.8 * min(w, 2), lambda w: 10.0 + w)
    assert table.best(7) == 2
    assert seen[0] == 5  # the old best is read first


def test_a_neighbour_far_behind_is_tried_less_often():
    near, far = DepthTable(), DepthTable()
    near.stats = {2: [3.0, 10.0, 9, 1, 0, 0, 9], 3: [2.9, 10.0, 9, 2, 0, 0, 9]}
    far.stats = {2: [3.0, 10.0, 9, 1, 0, 0, 9], 3: [0.75, 10.0, 9, 2, 0, 0, 9]}
    assert far._spacing(2, [3, 1]) > 3 * near._spacing(2, [3, 1])  # 16x at most
    assert far._spacing(2, [3, 1]) <= 16 * EXPLORE_EVERY


def test_eight_rows_stay_on_plain_and_exploration_stays_cheap():
    """code_c8: plain 18.3 ms (0.0548 tokens/ms) against width 1 at 55 ms / 1.74 tokens (0.031): the lane may only be read, not lived on."""
    table = DepthTable()
    ms = lambda w: 18.3 if w == 0 else 55.0  # noqa: E731
    tokens = lambda w: 1.0 if w == 0 else 1.74  # noqa: E731
    seen = _run(table, 1, 3000, tokens, ms)
    assert table.best(1) == 0
    steady = seen[200:]
    lane_share = sum(1 for w in steady if w) / len(steady)
    assert (
        lane_share <= 0.015
    )  # e9 spent 2.2% of its rounds there and made 372 tok/s; e10 0.3% and 418
    # a request start (every width read again) costs the one old best, not a sweep of lane widths
    table.restart()
    again = _run(table, 1, 60, tokens, ms)
    assert sum(1 for w in again if w) <= 12


def test_a_tie_does_not_flip_the_incumbent_and_a_clear_win_does():
    table = DepthTable()
    table._incumbent = 0
    for w, tok in ((0, 1.0), (2, 2.05)):  # 0.1333 against 0.1367: 2.5% ahead
        for _ in range(5):
            table.record(w, tok, 7.5 if w == 0 else 15.0)
            table.record(w, tok, 7.5 if w == 0 else 15.0)
    assert table._pick(7) == 0
    table.stats[2] = [3.0, 15.0, 9, 9, 0, 0, 9]  # 0.2 tokens/ms
    assert table._pick(7) == 2


def test_the_first_rounds_of_a_lane_width_are_warm_up():
    table = DepthTable()
    for _ in range(4):
        table.record(3, 2.0, 15.0)  # arrives at 3, then two warm-up rounds
    assert table.stats[3][2] == 1
