"""An 8K prompt does not wait out a 32K prefill (27B soak_mixed: 8K p99 TTFT 56 s beside 32K prompts)."""

from __future__ import annotations

from types import SimpleNamespace

from yunshu_engine.round_driver.driver import SHORT_STREAK_MAX, RoundDriver


def _row(n: int, done: int = 0):
    return SimpleNamespace(req=SimpleNamespace(ids=[0] * n), done=done)


def _plan(rows):
    me = SimpleNamespace(_short_streak=0)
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
    me = SimpleNamespace(_short_streak=0)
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
