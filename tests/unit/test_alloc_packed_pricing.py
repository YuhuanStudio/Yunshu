"""SPEC-27 lever L1: the allocator prices what the kernel actually runs.

The Qwen4 fused verify packs every row's window into one Σ-position buffer
(``arch/qwen4/flashnext.py`` ``fused_chain_forward``: the row windows are
concatenated, the hidden reshapes to ``total = spans[-1][1]``, HC/router/
experts run once over the packed rows), and the cost curve observes
``sum(lens)`` (driver.py, ``observe(at, ms)`` with ``at`` the packed total).
The driver nevertheless called ``allocate(..., padded=True)``, which prices a
step at ``fixed_rows * (1 + deepest)`` — every row right-padded to the deepest
window. The two agree only for uniform picks; on the mixed shape a "long row
at depth 0 while short rows draft" policy produces, padded pricing overprices
the window and prices the shape out (the reference numbers below: main's
padded pick rates 0.1765 tok/ms where the packed-sum optimum rates 0.2009,
+14%).

``test_depths_does_not_price_out_the_mixed_shape`` drives the driver's real
call site, so it fails on main (the padded price returns [0, 0, 0]) and passes
with the packed-sum price ([2, 0, 0]). The other two tests are invariant
guards that pass on both: the greedy's packed result equals the brute-force
optimum, and uniform rows keep their picks (equal rates round-robin the
grants, so uniform progress prices identically under both conventions).
"""

from itertools import product
from types import SimpleNamespace


def _sum_optimum(fixed: int, probs, curve, chain_ms: float) -> list[int]:
    """The rate-optimal allocation under packed-sum pricing, by exhaustive search."""
    best, best_counts = None, None
    for counts in product(*(range(len(p) + 1) for p in probs)):
        total = fixed + sum(counts)
        expected = len(probs) + sum(
            p[j] for p, c in zip(probs, counts, strict=True) for j in range(c)
        )
        rate = expected / max(curve(total) + chain_ms * max(counts, default=0), 1e-6)
        if best is None or rate > best:
            best, best_counts = rate, list(counts)
    return best_counts


def test_allocate_returns_the_packed_sum_optimum():
    from yunshu_engine.round_driver.allocate import CostCurve, allocate

    curve = CostCurve(points={1: 11.0, 2: 14.0, 3: 17.0, 4: 20.0})
    probs = [[0.9, 0.72], [0.05], [0.05]]
    got = allocate(3, probs, curve, 128, 0.0)
    assert got == [2, 0, 0]
    assert got == _sum_optimum(3, probs, curve, 0.0)


def _row(rates, room: int):
    return SimpleNamespace(
        rates=rates,
        req=SimpleNamespace(max_tokens=1000),
        generated=1000 - room - 1,
    )


def _depths_driver(curve, rows: int):
    from yunshu_engine.round_driver.driver import RoundDriver

    drv = object.__new__(RoundDriver)
    drv.batch = SimpleNamespace(rows=[None] * rows)
    drv.max_draft = 8
    drv.solo_draft = 0
    drv.chain_ms = 0.0
    # the curve's key carries the verify dispatch path: None = a family (or a lone row)
    # with one curve, whatever the gate says (SPEC-27 lead review 12-15)
    drv._costs = {(min(rows, 2), None): curve}
    drv.layer = SimpleNamespace(verify_path=lambda: None)
    drv._probe_calls = (
        1  # off every probe cadence: the allocator's own pick is the answer
    )
    return drv


def test_depths_does_not_price_out_the_mixed_shape():
    from yunshu_engine.round_driver.allocate import CostCurve

    # the shape SPEC-27's lever describes: a hot row that pays for a window and
    # two cold rows that do not. Priced at the packed sum, granting the hot row
    # twice is the optimum ([2, 0, 0], 0.2009 tok/ms). Main's padded price
    # (fixed x (1 + deepest): 6 and 9 packed rows for one/two drafts) rates
    # every grant below plain and returns [0, 0, 0] (0.1765) — the cold rows'
    # presence forces plain decode on the hot row, exactly what the spec's
    # lever (a) forbids ("a row that cannot pay for a window must not force
    # plain decode on the others").
    curve = CostCurve(points={1: 11.0, 2: 14.0, 3: 17.0, 4: 20.0})
    drv = _depths_driver(curve, 3)
    ready = [
        _row([0.9, 0.8], 2),
        _row([0.05, 0.05], 2),
        _row([0.05, 0.05], 2),
    ]
    assert drv._depths(ready) == [2, 0, 0]


def test_uniform_rows_keep_their_picks_under_the_packed_price():
    from yunshu_engine.round_driver.allocate import CostCurve

    # uniform rates round-robin the grants, so uniform progress packs the same
    # width under both conventions — the packed price must not perturb today's
    # picks (the step-0 matrix's rate-optimality analysis was measured under it)
    curve = CostCurve(points={4: 19.4, 8: 28.6, 12: 36.0})
    drv = _depths_driver(curve, 4)
    ready = [_row([0.9, 0.9, 0.9], 4) for _ in range(4)]
    assert drv._depths(ready) == [4, 4, 4, 4]
