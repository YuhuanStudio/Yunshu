"""One reading of "the reply was cut off" for every dialect (B-357, first step)."""

from __future__ import annotations

import pytest

from yunshu_gateway.wire.events import OutputState


@pytest.mark.parametrize(
    "state,cut",
    [
        ({"finish_reason": "stop"}, False),
        ({"finish_reason": "length"}, True),
        ({"finish_reason": "timeout"}, True),
        ({"finish_reason": "memory_limit"}, True),
        ({"finish_reason": "length", "matched_stop": "END"}, False),
        ({"finish_reason": "stop", "call_cut": True}, True),
    ],
)
def test_truncated(state, cut):
    assert OutputState(**state).truncated is cut
