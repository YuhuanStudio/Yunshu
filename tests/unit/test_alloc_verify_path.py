"""SPEC-27 lead review 12-15: the allocator's depth choice is stable on mixed batches under
per-row verify.

Window 83's served rerun (b_c4L, 4 short + 1 long row) measured the failure the fix removes:
the restack gate declined the fused verify launch mid-cell, the per-row regime's steps were
priced from the BATCHED curve (its key-10 sample, taken during the batched warmup, was never
re-measured — the allocator priced the width out and the staleness re-probe only re-prices
held keys), and the greedy re-rated from scratch every step, so the pick rotated between
near-equal allocations step after step (depth_hist [1,0,0,1,1]x141 / [0,0,1,1,1]x76 /
[1,1,1,0,0]x19 ...): 1208 drafted against the uniform arm's 1428, wall 13.77 s against
11.43 s on a 13.8 s cell.

Three mechanisms, each pinned here (all fail on main):
- ``allocate(prev=...)`` keeps the previous pick unless another allocation rates better by
  more than the hysteresis margin — the rule ``window_depth`` already applies to a lone row.
- the driver's step-cost curves are keyed by the verify dispatch path (the layer's
  ``verify_path`` stage): a declined regime is priced from measured per-row steps, never
  from the batched curve's keys. A lone row's verify is the per-row loop whatever the gate
  says, so it keeps one curve.
- the hysteresis carries only for the same rows: a join or a leave re-rates from scratch.
"""

from types import SimpleNamespace


def _row(rate: float, room: int):
    return SimpleNamespace(
        rates=[rate] * 4,
        req=SimpleNamespace(max_tokens=1000),
        generated=1000 - room - 1,
    )


def test_hysteresis_keeps_the_previous_pick_within_the_margin():
    from yunshu_engine.round_driver.allocate import CostCurve, allocate

    # the served shape: two near-equal allocations, the greedy's best by 4.4% over [1,0]
    # and 6.3% over [0,1] — the margin (5%) keeps the first and takes the second
    curve = CostCurve(points={2: 20.0, 3: 21.0, 4: 26.0})
    probs = [[0.9], [0.85]]
    assert allocate(2, probs, curve, 8, 0.0) == [1, 1]
    assert allocate(2, probs, curve, 8, 0.0, prev=[1, 0]) == [1, 0]
    assert allocate(2, probs, curve, 8, 0.0, prev=[0, 1]) == [1, 1]
    # a wider margin keeps both; a narrower one takes both
    assert allocate(2, probs, curve, 8, 0.0, prev=[0, 1], hysteresis=0.1) == [0, 1]
    assert allocate(2, probs, curve, 8, 0.0, prev=[1, 0], hysteresis=0.01) == [1, 1]


def test_hysteresis_clamps_the_previous_pick_into_a_shrunken_window():
    from yunshu_engine.round_driver.allocate import CostCurve, allocate

    curve = CostCurve(points={2: 20.0, 3: 21.0, 4: 26.0})
    # row 1's room collapsed to zero (a stop or the length limit): the held pick clamps
    # into what the windows still admit instead of returning a depth past the window
    assert allocate(2, [[0.9], []], curve, 8, 0.0, prev=[5, 5]) == [1, 0]


def _mode_driver(curves: dict, mode: list):
    from yunshu_engine.round_driver.driver import RoundDriver

    drv = object.__new__(RoundDriver)
    drv.batch = SimpleNamespace(rows=[None] * 5)
    drv.max_draft = 1
    drv.solo_draft = 0
    drv.chain_ms = 0.0
    drv._costs = dict(curves)
    drv.layer = SimpleNamespace(verify_path=lambda: mode[0])
    drv._probe_calls = (
        1  # off every probe cadence: the allocator's own pick is the answer
    )
    return drv


def test_per_row_regime_prices_from_its_own_curve():
    # the served b_c4L fix: the batched curve prices width 10 at 80 (its warmup sample with
    # the re-stack misses); the per-row curve prices it at 40 (measured per-row steps). Under
    # the declined dispatch the allocation must read the per-row curve — width 10 pays
    # (9.5/40.5 = 0.235 > plain 5/25 = 0.2) — and under the admitted dispatch the batched
    # curve prices it out (0.118 < 0.2).
    from yunshu_engine.round_driver.allocate import CostCurve

    batched = CostCurve(points={5: 25.0, 10: 80.0})
    perrow = CostCurve(points={5: 25.0, 10: 40.0})
    mode = ["per_row"]
    drv = _mode_driver({(2, "batched"): batched, (2, "per_row"): perrow}, mode)
    ready = [_row(0.9, 1) for _ in range(5)]
    assert drv._depths(ready) == [1] * 5
    # the gate re-admits: the same rows now price from the batched curve — width 10 is
    # priced out, and the held per-row pick does not survive the switch (0.118 x 1.05 < 0.2)
    mode[0] = "batched"
    assert drv._depths(ready) == [0] * 5


def test_hysteresis_does_not_carry_across_a_row_change():
    from yunshu_engine.round_driver.allocate import CostCurve

    # the batched curve prices width 10 at 48: the held all-1 pick rates 9.5/48 = 0.198,
    # within 5% of plain 0.2 — kept for the SAME rows, dropped for new ones (a join or a
    # leave re-rates from scratch, so the allocation never freezes a stale pick)
    batched = CostCurve(points={5: 25.0, 10: 48.0})
    perrow = CostCurve(points={5: 25.0, 10: 40.0})
    mode = ["per_row"]
    drv = _mode_driver({(2, "batched"): batched, (2, "per_row"): perrow}, mode)
    ready_a = [_row(0.9, 1) for _ in range(5)]
    assert drv._depths(ready_a) == [1] * 5
    mode[0] = "batched"
    assert drv._depths(ready_a) == [1] * 5  # same rows: hysteresis keeps the pick
    ready_b = [_row(0.9, 1) for _ in range(5)]
    assert drv._depths(ready_b) == [0] * 5  # new rows: re-rated from scratch


def test_a_lone_row_keeps_one_curve_whatever_the_gate_says():
    from yunshu_engine.round_driver.driver import RoundDriver

    # a lone row's verify is the per-row loop whatever the gate says (gated_delta_rows packs
    # per row below two spans), so its cost has no regime: one curve, mode None
    drv = object.__new__(RoundDriver)
    drv.layer = SimpleNamespace(verify_path=lambda: "per_row")
    assert drv._verify_mode(1) is None
    assert drv._verify_mode(2) == "per_row"
