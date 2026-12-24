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


def test_the_log_reports_what_the_client_was_told():
    from types import SimpleNamespace

    from yunshu_gateway.x_yunshu import finish_of

    ran = SimpleNamespace(stop_string_hit=False, finish_reason="stop")
    assert finish_of(ran) == "stop"
    assert (
        finish_of(ran, "truncated") == "length"
    )  # a call was lost at the model's stop
    assert finish_of(ran, "stop_string") == "stop"
    assert finish_of(ran, "complete") == "stop"


async def test_the_pipeline_leaves_the_ending_on_the_request(monkeypatch):
    from yunshu_engine.request import RequestOutput
    from yunshu_engine.request_tracker import current_request_info
    from yunshu_gateway.wire.pipeline import OutputEvents
    from yunshu_gateway.x_yunshu import RequestInfo

    info = RequestInfo("r", "POST", "/v1/chat/completions")
    token = current_request_info.set(info)

    async def replies():
        yield RequestOutput(
            request_id="r", new_text="a", finished=True, finish_reason="length"
        )

    try:
        async for _ in OutputEvents(replies()):
            pass
    finally:
        current_request_info.reset(token)
    assert info.ending == "truncated"
