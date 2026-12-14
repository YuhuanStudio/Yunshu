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

    # the stale key is not divisible by the row count (no uniform depth packs it):
    # the re-probe skips it and runs the next usable key instead — basin fix B. The old
    # stale_key handed back 18, 18 % 4 != 0 killed the round, and the correction never
    # ran (window 53's b_c2L held exactly such phantom keys older than the poison).
    drv = _fake_driver(reprobe_every - 1)
    c = CostCurve()
    for _ in range(trusted_samples):
        c.observe(18, 50.0)
    for _ in range(trusted_samples):
        c.observe(24, 30.0)
    assert drv._probe_depth(4, ready4, probs4, c, [1, 1, 1, 1]) == [
        5,
        5,
        5,
        5,
    ]  # key 24

    # the depth the key would need is past max_draft: skipped for the next usable key
    # (basin fix B — 40/4-1 = 9 > 8 no longer kills the round; key 16 runs at depth 3)
    drv = _fake_driver(reprobe_every - 1)
    c = CostCurve()
    for _ in range(trusted_samples):
        c.observe(40, 50.0)
    for _ in range(trusted_samples):
        c.observe(16, 30.0)
    assert drv._probe_depth(4, ready4, probs4, c, [3, 2, 1, 0]) == [3, 3, 3, 3]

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


# ── SPEC-27 lever L2: the shared curve's bootstrap ──────────────────────────
# The shared curve's empty prior costs 1 ms per packed row, so every drafted depth
# rates below plain ((1 + p) / 2 < 1 for any p < 1): a fresh curve never tries a
# window, and with it the only thing that could seed the curve — served concurrency
# drafts only incidentally (rsi-2's READY-S25 Part B measured a 0.0-0.05 drafted
# share). The lone row's probe_width is exactly this job for unmeasured widths; the
# shared curve now has the analogue: while no key above the packed plain total is
# measured, every probe_every rounds run one round at uniform depth 1, whose step
# is observed at fixed x 2 through the unchanged gates (cost_skip, COST_WARM_STEPS).


def test_multi_row_bootstrap_forces_depth1_while_unmeasured():
    from yunshu_engine.round_driver.driver import probe_every

    drv = _fake_driver(probe_every - 1)  # the call below is the probe_every-th
    c = CostCurve()
    c.observe(4, 20.0)  # the plain c4 step is measured; no window total is
    ready = [_fake_row() for _ in range(4)]
    probs = [[0.9, 0.7, 0.5] for _ in range(4)]
    assert drv._probe_depth(4, ready, probs, c, [0, 0, 0, 0]) == [1, 1, 1, 1]


def test_bootstrap_stops_once_a_window_key_is_measured():
    from yunshu_engine.round_driver.driver import probe_every

    drv = _fake_driver(probe_every - 1)
    c = CostCurve()
    c.observe(4, 20.0)
    c.observe(8, 24.0)  # the depth-1 window total, now measured
    ready = [_fake_row() for _ in range(4)]
    probs = [[0.9, 0.7, 0.5] for _ in range(4)]
    assert drv._probe_depth(4, ready, probs, c, [0, 0, 0, 0]) is None


def test_bootstrap_respects_cadence_and_guards():
    from yunshu_engine.round_driver.driver import probe_every

    ready4 = [_fake_row() for _ in range(4)]
    probs4 = [[0.9, 0.7, 0.5] for _ in range(4)]
    c = CostCurve()
    c.observe(4, 20.0)

    # off cadence: not this round
    drv = _fake_driver(probe_every)  # the call below is the probe_every+1-th
    assert drv._probe_depth(4, ready4, probs4, c, [0, 0, 0, 0]) is None

    # a row whose first draft lands too rarely to pay for a window: the cadence re-probe of a
    # MEASURED key stays guarded by probe_min_rate (the guard's original job)
    drv = _fake_driver(probe_every - 1)
    soft = ready4[:3] + [_fake_row(rate=0.3)]
    measured = CostCurve()
    measured.observe(4, 20.0)
    measured.observe(8, 24.0)  # a window key is measured: the cadence re-probe path
    assert drv._probe_depth(4, soft, probs4, measured, [0, 0, 0, 0]) is None

    # but an UNMEASURED curve's seed round is exempt from the guard: it is the only path to
    # any window price, and a collapsed cell is exactly the cell that can never reach the
    # guarded re-probe (the staleness trigger's reasoning, SPEC-27 lead review 12-15) — a
    # verify regime the gate declined starts with an unmeasured curve, and the rates frozen
    # under the old mixed-regime price sat below probe_min_rate
    drv = _fake_driver(probe_every - 1)
    assert drv._probe_depth(4, soft, probs4, c, [0, 0, 0, 0]) == [1, 1, 1, 1]

    # a row with no room for even one draft
    drv = _fake_driver(probe_every - 1)
    tight = ready4[:3] + [_fake_row(room=0)]
    assert drv._probe_depth(4, tight, probs4[:3] + [[]], c, [0, 0, 0, 0]) is None

    # max_draft below 1: no window exists to bootstrap
    drv = _fake_driver(probe_every - 1, max_draft=0)
    assert drv._probe_depth(4, ready4, probs4, c, [0, 0, 0, 0]) is None


# ── SPEC-27 lever L3: a thin key's price must survive one extreme sample ─────
# The served A/B (window 46, cell b_c2L — a 3-row batch, 2 short + 1 long): key
# 6 (the uniform depth-1 window total) had six 24-26 ms samples when a one-time
# 146.1 ms step — a row joining mid-batch, the same event class as the base arm's
# 46.6 ms sample — rose the slowly-rising key to 46.97. Under the packed price
# the marginal rate then preferred drafting the top-rate row alone ([1,0,0] held
# 387 of 400 calls, aggregate 165.6 tok/s against the base arm's uniform-round
# 200.0), and the pick that would disprove the bad price ([1,1,1] -> key 6) was
# never run again. The re-probe could not correct it either: its exclusion still
# computed in the retired padded coordinate (fixed x (1 + deepest) = 6), naming
# the poisoned key "current". The base arm survived only by padded pricing's
# accident — every deepest-1 shape priced identically — and 264 observations
# that diluted its outlier.


def test_thin_key_holds_its_price_against_an_extreme_rise():
    c = CostCurve()
    for ms in (26.6, 24.9, 26.2, 24.4, 25.1):
        c.observe(6, ms)  # the measured steady price, five samples
    c.observe(6, 146.1)  # an extreme rise on a thin key: a one-time event
    assert c.points[6] < 30.0  # holds ~25.1; the rise would take it to ~49.3
    c.observe(6, 46.0)  # a rise within 2x the held price is a real change
    assert c.points[6] < 31.0  # absorbed: ~25.1 + 0.2 x (46.0 - 25.1) ~ 29.3


def test_a_trusted_key_holds_its_price_against_the_first_extreme_rise():
    # SPEC-27 basin fix A: the distrust no longer expires with sample count. Window 53's
    # corrected b_c2L poisoned a TRUSTED key (8+ samples): one ~155 ms bill — an
    # overlapping long prefill, past the two-step `_cost_skip` gate — was absorbed at
    # full weight (25.3 -> 51.2), and the shallow picks that followed never sampled
    # key 6 again for 156 rounds. The first consecutive extreme sample now moves the
    # price not at all, on any key at any count; it still counts and ages the key, so
    # the staleness re-probe can find it.
    c = CostCurve()
    for _ in range(2 * trusted_samples):
        c.observe(6, 25.0)  # a trusted key, eight samples at ~25
    c.observe(6, 155.0)  # the w53 poison: one extreme bill
    assert c.points[6] < 30.0  # held: the price never moved


def test_a_sustained_extreme_rise_is_absorbed_on_the_second_consecutive_sample():
    # a genuinely sustained regime change is real: the second consecutive extreme sample
    # is absorbed, so a key whose price truly doubled does move (once).
    c = CostCurve()
    for _ in range(trusted_samples):
        c.observe(6, 25.0)
    c.observe(6, 146.1)  # first consecutive extreme: held
    assert c.points[6] < 30.0
    c.observe(6, 146.1)  # second consecutive extreme: a sustained regime — absorbed
    assert c.points[6] > 40.0  # 25 + 0.2 x (146.1 - 25) ~ 49.2


def test_a_normal_sample_between_extremes_resets_the_streak():
    # two extremes with a normal sample between are two one-time events, not a regime:
    # the normal sample resets the streak and the next extreme is distrusted again.
    c = CostCurve()
    for _ in range(trusted_samples):
        c.observe(6, 25.0)
    c.observe(6, 146.1)  # extreme 1: held
    assert c.points[6] < 30.0
    c.observe(6, 30.0)  # a normal sample (30 < 2 x 25): resets the streak
    c.observe(6, 146.1)  # extreme 2, streak 1 again: held
    assert c.points[6] < 35.0


def test_a_thin_outlier_does_not_price_out_drafting():
    from yunshu_engine.round_driver.allocate import allocate, chain

    c = CostCurve()
    c.observe(3, 17.7)  # the plain 3-row step
    for ms in (26.6, 24.9, 26.2, 24.4, 25.1):
        c.observe(6, ms)  # uniform depth-1 rounds, five samples around 25 ms
    c.observe(6, 146.1)  # the one-time event
    probs = [
        chain([0.989, 0.9, 0.8], 4),
        chain([0.754, 0.7, 0.6], 4),
        chain([0.754, 0.7, 0.6], 4),
    ]
    picked = allocate(3, probs, c, 128, 0.45)
    # the mainline absorbs the outlier (key 6 -> ~49 ms), prices every draft out
    # ([0,0,0] here — the b_c2L lock-in's extreme form); every key holds its first
    # consecutive extreme (basin fix A) and both slower rows keep drafting.
    assert picked[1] >= 1 and picked[2] >= 1


def test_reprobe_excludes_the_packed_current_key():
    from yunshu_engine.round_driver.driver import reprobe_every

    # the b_c2L lock-in's re-probe blind spot: picked [1,0,0] packs total 4, but
    # the padded exclusion named key 6 (3 x (1+1)) "current" — the poisoned,
    # stalest key — and the re-probe fell to key 3 at depth 0 (the all-plain
    # oscillation). The packed exclusion re-runs the uniform depth-1 round that
    # disproves the bad price.
    drv = _fake_driver(reprobe_every - 1)  # the call below is the 128th
    c = CostCurve()
    c.observe(6, 25.0)  # the stalest sample: the key the lock-in priced out
    c.observe(3, 17.7)
    c.observe(4, 20.0)
    c.observe(5, 19.9)
    c.observe(7, 29.1)
    ready = [_fake_row() for _ in range(3)]
    probs = [[0.9, 0.7, 0.5] for _ in range(3)]
    assert drv._probe_depth(3, ready, probs, c, [1, 0, 0]) == [1, 1, 1]


# ── SPEC-27 basin fix B: the staleness-triggered re-probe ───────────────────
# Window 53's two basins share one lock: the allocator stops sampling the
# wrong-priced key (b_c2L's poisoned trusted key; a_c4's compile-inflated first
# batched-verify sample at key 8), and every correction mechanism sits behind
# probe_min_rate — which the cell's own collapsed rates keep failing, so the
# cadence re-probe (every reprobe_every rounds) never reaches the poison. The
# staleness trigger runs BEFORE that guard: a usable key unsampled for
# stale_reprobe_after observations is re-priced out of turn — one uniform round,
# at most once per window.


def test_usable_stale_keys_filters_and_orders():
    c = CostCurve()
    c.observe(6, 25.0)  # usable at fixed=3: 6 % 3 == 0, depth 1 — the oldest sample
    c.observe(3, 17.7)  # depth 0 at fixed=3 (a plain round): unusable
    c.observe(4, 20.0)  # 4 % 3 != 0: no uniform round packs it
    c.observe(8, 24.0)  # 8 % 3 != 0
    c.observe(12, 30.0)  # usable: depth 3
    c.observe(7, 29.0)  # 7 % 3 != 0
    assert c.usable_stale_keys(3, 8, current=6) == [12]  # the current key is skipped
    assert c.usable_stale_keys(3, 8, current=4) == [6, 12]  # oldest sample first
    assert c.usable_stale_keys(3, 1, current=4) == [6]  # depth past max_draft: unusable


def test_the_staleness_trigger_reprices_a_key_below_the_rate_guard():
    # window 53's a_c4 shape: the first batched-verify launch compiled into key 8 at
    # +4 ms over its true price; the allocator's marginal cost for a uniform depth-1
    # round rose, every pick went shallow, and key 8 was never sampled again — while
    # the rates that slid under the shallow picks sit below probe_min_rate, where the
    # cadence re-probe can never reach. The trigger re-prices key 8 anyway.
    from yunshu_engine.round_driver.driver import stale_reprobe_after

    drv = _fake_driver(3)  # far from any cadence
    c = CostCurve()
    c.observe(8, 30.7)  # the compile-inflated observation of key 8
    for _ in range(stale_reprobe_after):  # observations that never sample key 8
        c.observe(7, 25.7)  # the shallower totals the allocator fell back to
    ready = [_fake_row(rate=0.4) for _ in range(4)]  # collapsed, below probe_min_rate
    probs = [[0.4, 0.3, 0.2] for _ in range(4)]
    assert drv._probe_depth(4, ready, probs, c, [0, 0, 0, 0]) == [1, 1, 1, 1]


def test_the_staleness_trigger_waits_for_stale_reprobe_after():
    from yunshu_engine.round_driver.driver import stale_reprobe_after

    drv = _fake_driver(3)
    c = CostCurve()
    c.observe(8, 30.7)
    for _ in range(stale_reprobe_after - 1):  # key 8 is one tick short of stale
        c.observe(7, 25.7)
    ready = [_fake_row() for _ in range(4)]
    probs = [[0.9, 0.7, 0.5] for _ in range(4)]
    assert drv._probe_depth(4, ready, probs, c, [0, 0, 0, 0]) is None


def test_the_staleness_trigger_fires_at_most_once_per_window():
    from yunshu_engine.round_driver.driver import stale_reprobe_after

    drv = _fake_driver(1)
    c = CostCurve()
    c.observe(8, 30.7)
    for _ in range(stale_reprobe_after + 1):
        c.observe(7, 25.7)
    ready = [_fake_row() for _ in range(4)]
    probs = [[0.9, 0.7, 0.5] for _ in range(4)]
    assert drv._probe_depth(4, ready, probs, c, [0, 0, 0, 0]) == [1, 1, 1, 1]
    # the fire stashed its tick: the same stale key one observation later is held off —
    # a forced or ngram row can override the re-price round, and the trigger must not
    # spam uniform rounds while the cell keeps not sampling the key
    c.observe(7, 25.7)
    drv._probe_calls += 1
    assert drv._probe_depth(4, ready, probs, c, [0, 0, 0, 0]) is None
