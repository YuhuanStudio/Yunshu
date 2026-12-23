"""A looping reply can be ended early, and only when asked (B-139)."""

from __future__ import annotations

import pytest

from tests.support.round_driver_generic_support import (  # noqa: F401,F811
    TinyLM,
    cpu_and_clear_log,  # noqa: F401,F811
    make,
    prompt,
    request,
    run,
    tokens,
)
from yunshu_engine.repeat_watch import MAX_PERIOD, RepeatWatch

pytest.importorskip("mlx_vlm")


def _fed(watch, ids):
    context = [101, 102, 103]
    for n, token in enumerate(ids, 1):
        context.append(token)
        if watch.add(context):
            return n
    return None


def test_a_repeating_block_is_found_and_ordinary_text_is_not():
    assert _fed(RepeatWatch(20), [5] * 40) == 20
    block = [1, 2, 3, 4, 5, 6, 7]
    stopped = _fed(RepeatWatch(50), block * 20)
    assert 40 < stopped <= 57
    assert _fed(RepeatWatch(50), list(range(500))) is None
    # repeats broken by one different token each time never reach the limit
    assert (
        _fed(RepeatWatch(50), [t for i in range(10) for t in (*block * 4, 100 + i)])
        is None
    )
    long = list(range(MAX_PERIOD + 1))
    assert _fed(RepeatWatch(100), long * 5) is None


def test_the_row_ends_as_length_only_when_the_setting_is_on(monkeypatch):
    lm = TinyLM()
    ids = prompt(10)  # this tiny model repeats one token
    d = make(lm)
    plain = tokens(run(d, [request(lm, ids, n=40, handle="a")]), "a")
    assert len(plain) == 40
    monkeypatch.setenv("YUNSHU_REPEAT_STOP_TOKENS", "8")
    d = make(lm)
    events = run(d, [request(lm, ids, n=40, handle="a")])["a"]
    assert len(events) < 40 and events[-1].finish == "length"
    assert [e.token for e in events] == plain[: len(events)]
