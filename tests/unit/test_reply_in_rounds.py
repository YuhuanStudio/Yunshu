"""A reply made in rounds (a search between them): its speed and its wait are those of all of it, not of the last round."""

from __future__ import annotations

import pytest

from yunshu_engine.batch_runner import RunStats
from yunshu_engine.request_tracker import RequestTracker, current_request_info
from yunshu_gateway.x_yunshu import RequestInfo, build_stats


def _round(
    submit: float, first: float, last: float, tokens: int, prompt: int
) -> RunStats:
    st = RunStats()
    st.t_submit, st.t_admit, st.t_prefill_start = submit, submit, submit + 0.1
    st.t_first, st.t_last = first, last
    st.generated, st.prompt_tokens, st.cached_tokens = tokens, prompt, 0
    return st


@pytest.fixture
def info():
    info = RequestInfo("req_1", "POST", "/v1/responses", arrived=100.0)
    token = current_request_info.set(info)
    yield info
    current_request_info.reset(token)


def _run(info: RequestInfo, rounds: list[RunStats]) -> dict:
    tracker = RequestTracker()
    for i, st in enumerate(rounds):
        gen = tracker.register(f"resp-{i}", model="m")
        gen.cancel_event.run_stats = st  # as the runner does
        tracker.unregister(f"resp-{i}")
    info.t_done = rounds[-1].t_last
    return build_stats(
        info,
        {
            "prompt_tokens": rounds[-1].prompt_tokens,
            "completion_tokens": sum(st.generated for st in rounds),
        },
    )


def test_the_speed_is_that_of_every_round(info):
    # two rounds at 100 tok/s; all the tokens over the last round's second gave 301
    out = _run(info, [_round(100, 101, 103, 201, 50), _round(110, 111, 112, 101, 400)])
    assert out["decode_tps"] == 100.0
    assert out["decode_tokens"] == 300 and out["decode_ms"] == 3000.0
    assert out["timings"]["predicted_per_second"] == 100.0
    assert out["completion_tokens"] == 302


def test_the_wait_is_the_one_before_the_first_token(info):
    out = _run(info, [_round(100, 101, 103, 201, 50), _round(110, 111, 112, 101, 400)])
    assert out["ttft_ms"] == 1000.0
    at = out["offsets_ms"]
    assert (at["prefill_start"], at["first_token"]) == (100.0, 1000.0)
    assert at["last_token"] == 12_000.0
    # both prompts, over both prefills
    assert out["prefill_tokens"] == 450 and out["prefill_ms"] == 1800.0


def test_one_round_is_as_it_was(info):
    out = _run(info, [_round(100, 101, 103, 201, 50)])
    assert out["decode_tps"] == 100.0 and out["ttft_ms"] == 1000.0
    assert out["prefill_tokens"] == 50 and out["prefill_ms"] == 900.0
