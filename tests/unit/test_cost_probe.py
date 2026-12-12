from yunshu_engine.round_driver.allocate import CostCurve, trusted_samples


def test_probe_width_prefers_least_measured():
    c = CostCurve()
    c.observe(1, 10.0)
    c.observe(2, 11.0)
    c.observe(4, 23.0)
    assert c.probe_width([2, 3, 4]) == 3  # never measured


def test_probe_width_stops_when_trusted():
    c = CostCurve()
    for w in (2, 3, 4):
        for _ in range(trusted_samples):
            c.observe(w, 12.0)
    assert c.probe_width([2, 3, 4]) is None


def test_probe_replaces_inflated_first_sample():
    c = CostCurve()
    c.observe(1, 10.0)
    c.observe(2, 11.0)
    c.observe(4, 23.0)
    for _ in range(6):
        c.observe(4, 14.0)
    assert c.points[4] < 16.0


def test_stale_width_reprobes_a_trusted_but_wrong_price():
    # production 12-09: a two-token window priced at 55.6 ms from samples that carried another request's
    # prefill span, trusted, so never probed again (MTP drafted nothing for 22 minutes)
    c = CostCurve()
    for _ in range(trusted_samples):
        c.observe(2, 55.6)
    for _ in range(trusted_samples):
        c.observe(3, 58.4)
    c.observe(1, 11.5)
    assert c.probe_width([2, 3, 4]) == 4
    c.observe(4, 91.9)
    assert c.probe_width([2, 3, 4]) is None or c.probe_width([2, 3, 4]) == 4
    assert c.stale_width([2, 3, 4], current=1) == 2  # oldest sample
    for _ in range(5):
        c.observe(2, 16.0)
    assert c.points[2] < 20.0
    assert c.stale_width([2, 3, 4], current=1) == 3


def test_stale_width_skips_the_current_width():
    c = CostCurve()
    c.observe(2, 15.0)
    c.observe(3, 17.0)
    assert c.stale_width([2, 3], current=2) == 3
    assert c.stale_width([2], current=2) is None


# ── SPEC-25 Part B: the multi-row (shared) curve's re-probe ─────────────────
# The shared curve is keyed by packed totals (fixed rows x window); production 12-09's failure mode
# (a width priced at 55.6 ms from another request's prefill span, trusted, never run again) applies
# to every total the allocator stops picking, and the stale_width re-probe never reached this curve.


def test_stale_key_reprobes_a_synthetic_curve_that_goes_stale():
    # c4 steps: total 16 (window 4) priced wrong during a prefill overlap and trusted; the allocator
    # fell back to narrower totals (12), which are observed honestly — 16 stays frozen high because
    # nothing wider than it is ever sampled (a wider cheap sample would clamp it down, by design).
    c = CostCurve()
    for _ in range(trusted_samples):
        c.observe(16, 55.6)
    for _ in range(trusted_samples):
        c.observe(12, 20.0)
    assert c.points[16] == 55.6  # the wrong price survived the narrower observations
    assert c.stale_key(current=24) == 16  # the oldest sample, and not the current key
    assert c.stale_key(current=16) == 12  # skips the key the step is running now
    assert c.stale_key(current=12) == 16
    assert CostCurve().stale_key(16) is None  # an empty curve holds nothing to re-price
    # the re-probe round lands at the true price: the fast fall drags it down within a few rounds
    for _ in range(5):
        c.observe(16, 16.0)
    assert c.points[16] < 20.0
    assert (
        c.stale_key(current=20) == 12
    )  # 16 is the newest sample now; 12 is the stale one


def _fake_driver(probe_calls: int, max_draft: int = 8):
    from yunshu_engine.round_driver.driver import RoundDriver

    drv = object.__new__(RoundDriver)
    drv._probe_calls = probe_calls
    drv.max_draft = max_draft
    return drv


def _fake_row(rate: float = 0.9, room: int = 989):
    from types import SimpleNamespace

    return SimpleNamespace(
        rates=[rate, 0.5],
        req=SimpleNamespace(max_tokens=1000),
        generated=1000 - room - 1,
    )


def test_multi_row_reprobe_forces_one_uniform_depth_round():
    from yunshu_engine.round_driver.driver import reprobe_every

    drv = _fake_driver(reprobe_every - 1)  # the call below is the 128th
    c = CostCurve()
    for _ in range(trusted_samples):
        c.observe(16, 55.6)  # stale: window 4 at c4, priced wrong
    for _ in range(trusted_samples):
        c.observe(12, 20.0)  # the narrower totals the allocator fell back to
    ready = [_fake_row() for _ in range(4)]
    probs = [[0.9, 0.7, 0.5] for _ in range(4)]
    # the allocator picked deepest=2 (current total 12); the stale key 16 is reachable: 16/4-1 = 3
    assert drv._probe_depth(4, ready, probs, c, [2, 1, 0, 0]) == [3, 3, 3, 3]


def test_multi_row_reprobe_skips_unreachable_keys():
    from yunshu_engine.round_driver.driver import reprobe_every

    ready4 = [_fake_row() for _ in range(4)]
    probs4 = [[0.9, 0.7, 0.5] for _ in range(4)]

    # not every batch row ready: a row not drafting contributes one position, the sum misses the key
    drv = _fake_driver(reprobe_every - 1)
    c = CostCurve()
    for _ in range(trusted_samples):
        c.observe(16, 55.6)
    assert drv._probe_depth(4, ready4[:2], probs4[:2], c, [2, 1]) is None

    # the stale key is not divisible by the row count (no uniform depth packs it)
    drv = _fake_driver(reprobe_every - 1)
    c = CostCurve()
    for _ in range(trusted_samples):
        c.observe(18, 50.0)
    for _ in range(trusted_samples):
        c.observe(24, 30.0)
    assert drv._probe_depth(4, ready4, probs4, c, [5, 4, 3, 2]) is None  # 18 % 4 == 2

    # the depth the key would need is past max_draft
    drv = _fake_driver(reprobe_every - 1)
    c = CostCurve()
    for _ in range(trusted_samples):
        c.observe(40, 50.0)
    for _ in range(trusted_samples):
        c.observe(16, 30.0)
    assert (
        drv._probe_depth(4, ready4, probs4, c, [3, 2, 1, 0]) is None
    )  # 40/4-1 = 9 > 8

    # a ready row's room is below the depth the key would need
    drv = _fake_driver(reprobe_every - 1)
    c = CostCurve()
    for _ in range(trusted_samples):
        c.observe(20, 50.0)
    for _ in range(trusted_samples):
        c.observe(16, 30.0)
    tight = ready4[:3] + [_fake_row(room=2)]  # room 2 < depth 4
    assert drv._probe_depth(4, tight, probs4, c, [3, 2, 1, 0]) is None

    # one row's first draft lands too rarely to pay for a deeper window
    drv = _fake_driver(reprobe_every - 1)
    c = CostCurve()
    for _ in range(trusted_samples):
        c.observe(16, 55.6)
    for _ in range(trusted_samples):
        c.observe(12, 20.0)
    soft = ready4[:3] + [_fake_row(rate=0.3)]
    assert drv._probe_depth(4, soft, probs4, c, [2, 1, 0, 0]) is None


def test_multi_row_has_no_under_measured_width_probe():
    from yunshu_engine.round_driver.driver import probe_every

    # the probe_every branch (least-measured width) stays a lone-row mechanism: a multi-row step on
    # a probe_every round does not probe
    drv = _fake_driver(probe_every - 1)
    c = CostCurve()
    for _ in range(trusted_samples):
        c.observe(16, 55.6)
    for _ in range(trusted_samples):
        c.observe(12, 20.0)
    ready4 = [_fake_row() for _ in range(4)]
    probs4 = [[0.9, 0.7, 0.5] for _ in range(4)]
    assert drv._probe_depth(4, ready4, probs4, c, [2, 1, 0, 0]) is None
    assert drv._probe_calls == probe_every


def test_lone_row_probe_behaviour_is_unchanged():
    from yunshu_engine.round_driver.driver import probe_every, reprobe_every

    # the re-probe branch: the stalest other width, one round
    drv = _fake_driver(reprobe_every - 1)
    c = CostCurve()
    for _ in range(trusted_samples):
        c.observe(2, 55.6)
    for _ in range(trusted_samples):
        c.observe(3, 30.0)
    for _ in range(trusted_samples):
        c.observe(4, 25.0)
    row = [_fake_row()]
    probs = [[0.9, 0.7, 0.5]]
    assert drv._probe_depth(1, row, probs, c, [1]) == [
        2
    ]  # stalest other than current (2): width 3

    # the probe_every branch: the least-measured width when the curve is still thin
    drv = _fake_driver(probe_every - 1)
    c = CostCurve()
    for _ in range(trusted_samples):
        c.observe(2, 12.0)
    for _ in range(trusted_samples):
        c.observe(3, 13.0)
    assert drv._probe_depth(1, [_fake_row()], [[0.9, 0.7, 0.5]], c, [1]) == [
        3
    ]  # width 4 unmeasured

    # a quiet round between the cadences does not probe
    drv = _fake_driver(3)
    c = CostCurve()
    for _ in range(trusted_samples):
        c.observe(2, 12.0)
    assert drv._probe_depth(1, [_fake_row()], [[0.9, 0.7, 0.5]], c, [1]) is None
