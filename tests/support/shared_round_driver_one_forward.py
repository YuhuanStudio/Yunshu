"""Shared helpers of test_round_driver_one_forward.py (moved to tests/support so other test modules do not import a test module)."""

from __future__ import annotations

from tests.support.driver_layers import layer_for

PROMPT = [(7 * i + 11) % 500 for i in range(150)]


def _joined(lm, plain_verify):
    from yunshu_engine.round_driver.driver import Request, RoundDriver

    d = RoundDriver(
        lm, layer=layer_for(lm), plain_verify=plain_verify, stop_tokens=set(), chunk=64
    )
    d.add(Request(PROMPT, 8, handle=0))
    steps = 0
    while not d.batch.rows:
        d.step()
        steps += 1
        assert steps < 50
    return d
