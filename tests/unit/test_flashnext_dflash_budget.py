"""The Flash-Next DFlash width budget learns the plain step's cost, so it does not collapse to width 0.

Served Qwen4-35B-A3B measured (selector chain, one row): a verified round costs about 10 ms plain, 15.6 / 18.3 / 19.5 / 21 / 25 ms
at 1 / 2 / 3 / 4 / 7 drafts, and math lands at least 1 / 2 / .. / 7 drafts with chance 0.90 / 0.80 / 0.70 / 0.58 / 0.47 / 0.41 / 0.35. The lane only fed the budget rounds
that drafted, so a width-0 round was never measured, its cost stayed an extrapolation near 1 ms and the budget stuck at 0 (0.2 drafts a round served).
"""

import random

from yunshu_engine.spec_schedule import NodeBudget

COST = {0: 10.0, 1: 15.6, 2: 18.3, 3: 19.5, 4: 21.0, 5: 22.4, 6: 23.7, 7: 25.0}
MATH = [0.90, 0.80, 0.70, 0.58, 0.47, 0.41, 0.35]
PROSE = [0.64, 0.41, 0.23, 0.14, 0.09, 0.06, 0.04]


def run(p, rounds=400, observe_plain=True, seed=1):
    rng = random.Random(seed)
    budget = NodeBudget(7, prior=[0.74, 0.49, 0.29, 0.19, 0.12, 0.09, 0.08])
    chosen = []
    for i in range(rounds):
        n = budget.choose(1000)
        u = rng.random()  # p[k] is the chance a round lands at least k + 1 drafts, as the lane's histogram reports it
        landed = sum(1 for k in range(n) if u < p[k])
        chosen.append(n)
        if n or observe_plain:
            budget.observe(
                n, range(landed), COST[n] * rng.uniform(0.97, 1.03), first=i == 0
            )
    return chosen[200:]


def mean(xs):
    return sum(xs) / len(xs)


def test_the_budget_that_sees_plain_steps_settles_on_a_paying_width():
    math = run(MATH)
    assert mean(math) >= 3, mean(math)  # the measured optimum is 3-7 drafts
    prose = run(PROSE)
    assert 1 <= mean(prose) <= 4, mean(
        prose
    )  # the measured optimum is 2-3, never the full 7


def test_without_plain_observations_the_budget_collapses_to_zero():
    assert mean(run(MATH, observe_plain=False)) < 1


# 32K, measured (served Qwen4-35B-A3B oQ4e, prose, one row; runs c40h-q4-off-32k / -mtp-32k / -dflash-32k): a plain step 11.0 ms a round,
# MTP 16.0 ms; the DFlash lane at 2.7 drafts a round 23.9 ms. A drafted round is modelled as the 1K fixed drafting cost over plain
# (14.6 - 9.5 = 5.1 ms) plus a per-row cost fitted to that one point (2.9 ms a row, against 1.6 at 1K: attention over 32K).
COST_32K = {0: 11.0, **{n: 16.1 + 2.9 * n for n in range(1, 8)}}


def replay(p, phases, seed=1):
    """phases: (rounds, context, cost table). The chosen width and the realised tokens per ms of every round, per phase."""
    rng = random.Random(seed)
    budget = NodeBudget(7, prior=[0.74, 0.49, 0.29, 0.19, 0.12, 0.09, 0.08])
    out, first = [], True
    for rounds, ctx, cost in phases:
        chosen, tokens, ms = [], 0.0, 0.0
        for _ in range(rounds):
            n = budget.choose(1000, ctx)
            u = rng.random()
            landed = sum(1 for k in range(n) if u < p[k])
            cycle = cost[n] * rng.uniform(0.97, 1.03)
            budget.observe(n, range(landed), cycle, first=first)
            first = False
            chosen.append(n)
            tokens += 1 + landed
            ms += cycle
        out.append((chosen[rounds // 2 :], tokens / ms))
    return out


def test_a_context_aware_budget_does_not_keep_the_1k_widths_at_32k():
    phases = [(300, 1200, COST), (300, 33000, COST_32K)]
    (short, _), (long, rate) = replay(PROSE, phases)
    assert 1 <= mean(short) <= 4
    assert (
        mean(long) < 1
    )  # at 32K the plain step is the best prose round (the chain lands 2.05 tokens in 24.3 ms against 1 in 11.5)
    assert (
        rate >= 0.93 / COST_32K[0]
    )  # within probe cost of the plain step's tokens per ms, never the 1K widths' 0.082


def test_the_32k_budget_still_drafts_where_drafting_pays():
    phases = [(300, 1200, COST), (300, 33000, COST_32K)]
    (_, _), (long, rate) = replay(MATH, phases)
    assert (
        mean(long) >= 2
    )  # math: 3 drafts land 3.3 tokens in 24.8 ms against 1 in 11.0
    assert rate > 1.2 / COST_32K[0]


def test_without_the_context_the_budget_stays_wider_at_32k_than_the_plain_step_pays():
    """A table measured at 1K applied at 32K keeps drafting widths that land less per ms than the plain step; the context-aware table
    re-measures at the new length and goes to the plain step."""
    aware = replay(PROSE, [(300, 1200, COST), (300, 33000, COST_32K)])[1][0]
    blind = replay(PROSE, [(300, None, COST), (300, None, COST_32K)])[1][0]
    assert mean(aware) < mean(blind)


def test_a_batch_round_is_filed_under_the_packs_width_not_the_rows_own():
    """Four rows share one verify: a row that drafted nothing while the others drafted three saw a three-wide round's time, and filing that
    under width 0 made the plain step look as slow as the wide round (served four-way: every width read about 50 ms)."""
    budget = NodeBudget(7)
    budget.observe(0, [], 50.0, cost_key=3)
    budget.observe(3, range(2), 52.0, cost_key=3)
    budget.observe(0, [], 17.0)  # an all-plain step: its own width
    assert sorted(budget.samples) == [0, 3]
    assert budget.samples[3] == [50.0, 52.0] and budget.samples[0] == [17.0]
