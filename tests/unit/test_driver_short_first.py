"""An 8K prompt does not wait out a 32K prefill (27B soak_mixed: 8K p99 TTFT 56 s beside 32K prompts)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from yunshu_engine.round_driver.driver import SHORT_STREAK_MAX, RoundDriver
from yunshu_engine.serving.work_scheduler import POLICY


def _row(n: int, done: int = 0, passed_s: float = 0.0):
    return SimpleNamespace(
        req=SimpleNamespace(ids=[0] * n), done=done, hit=done, passed_s=passed_s
    )


def _plan(rows):
    me = SimpleNamespace(_short_streak=0, _prefill_rate=2000.0)
    return RoundDriver._short_first(me, rows), me


def test_8k_prompt_jumps_a_32k_prompt():
    long_, mid = _row(32768), _row(8200)
    plan, _ = _plan([long_, mid])
    assert plan == [mid]


def test_a_prompt_of_comparable_length_does_not_jump():
    a, b = _row(32768), _row(24000)
    plan, _ = _plan([a, b])
    assert plan == [a, b]


def test_the_long_prompt_still_gets_a_step_after_the_streak():
    long_, mid = _row(32768), _row(8200)
    me = SimpleNamespace(_short_streak=0, _prefill_rate=2000.0)
    plans = [
        RoundDriver._short_first(me, [long_, mid]) for _ in range(SHORT_STREAK_MAX + 1)
    ]
    assert plans[-1] == [long_, mid]


def test_a_step_holds_only_the_shortest_tier():
    long_, mid, short, tiny = _row(32768), _row(8200), _row(2100), _row(1000)
    plan, _ = _plan([long_, mid, short, tiny])
    assert plan == [tiny, short]
    plan, _ = _plan([long_, mid, short])
    assert plan == [short]
    plan, _ = _plan([long_, mid])
    assert plan == [mid]


def test_a_prompt_that_is_mostly_restored_goes_before_a_cold_one():
    cold, warm = _row(30000), _row(100000, done=80000)
    plan, _ = _plan([cold, warm])
    assert plan == [warm, cold]  # 20000 left against 30000: too many to count as short


@pytest.mark.parametrize(
    "older, younger, rate, passes",
    [
        ((30000, 0, 0.0), (18000, 80000), 2000.0, True),
        ((30000, 0, 0.0), (18000, 80000), 0.0, False),  # no step was timed yet
        ((30000, 0, 0.0), (18000, 80000), 1500.0, False),  # 12 s: over the bound
        ((30000, 0, 2.0), (18000, 80000), 2000.0, False),  # 2 + 9 s
        ((30000, 0, 0.0), (18000, 10000), 2000.0, False),  # mostly cold itself
        ((18000, 0, 0.0), (18000, 80000), 2000.0, False),  # nothing gained
    ],
)
def test_what_may_pass(older, younger, rate, passes):
    left, restored, passed = older
    rows = [(left, restored, left + restored, passed), (*younger, sum(younger), 0.0)]
    assert POLICY.cached_first(rows, rate) == (1 if passes else None)


def test_every_older_prompt_has_its_own_bound():
    fresh, tired = (30000, 0, 30000, 0.0), (30000, 0, 30000, 9.0)
    warm = (8000, 80000, 88000, 0.0)
    assert POLICY.cached_first([fresh, warm], 2000.0) == 1
    assert POLICY.cached_first([fresh, tired, warm], 2000.0) is None


def test_a_cold_prompt_is_passed_for_ten_seconds_at_most():
    """An endless stream of restored prompts, one always waiting."""
    rate, step = 2000.0, 2048
    me = SimpleNamespace(_short_streak=0, _prefill_rate=rate)
    cold = _row(40000)
    rows, stood = [cold, _row(100000, done=86000)], 0.0
    for _ in range(200):
        before = [(r, r.done) for r in rows]
        first = RoundDriver._short_first(me, list(rows))[0]
        first.done = min(first.done + step, len(first.req.ids))
        stood += 0.0 if first is cold else step / rate
        RoundDriver._note_passed(me, before, step / rate)
        if cold.done == 40000:
            break
        rows = [r for r in rows if r.done < len(r.req.ids)]
        if len(rows) == 1:
            rows.append(_row(100000, done=86000))
    assert cold.done == 40000
    assert 5.0 < stood <= POLICY.CACHED_FIRST_S + step / rate


def test_only_a_prompt_that_stood_still_was_passed():
    me = SimpleNamespace(_prefill_rate=0.0)
    old, mid, young = _row(100), _row(100), _row(100)
    before = [(r, 0) for r in (old, mid, young)]
    mid.done = 50
    RoundDriver._note_passed(me, before, 0.5)
    assert (old.passed_s, mid.passed_s, young.passed_s) == (0.5, 0.0, 0.0)
    assert me._prefill_rate == 100.0
