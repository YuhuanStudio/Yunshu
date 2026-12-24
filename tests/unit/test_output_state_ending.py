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


@pytest.mark.parametrize(
    "state,ending",
    [
        ({"finish_reason": "stop"}, "complete"),
        ({"finish_reason": "stop", "matched_stop": "END"}, "stop_string"),
        ({"finish_reason": "length"}, "truncated"),
        ({"finish_reason": "cancel", "call_cut": True}, "engine_stopped"),
        ({"finish_reason": "content_filter"}, "content_filter"),
    ],
)
def test_ending(state, ending):
    assert OutputState(**state).ending == ending


def test_counts_are_the_state_s_numbers():
    state = OutputState(
        prompt_tokens=7, completion_tokens=5, reasoning_tokens=2, cached_tokens=3
    )
    assert tuple(state.counts()) == (7, 5, 2, 3)
