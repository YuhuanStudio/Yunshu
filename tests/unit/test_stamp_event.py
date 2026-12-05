"""x_yunshu stats are stamped on the typed event by the protocol serializers (no byte rewriting)."""

import json

from yunshu_engine.request_tracker import current_request_info
from yunshu_gateway import streaming
from yunshu_gateway.wire.encoders import anthropic as anth
from yunshu_gateway.wire.encoders import chat as chat_enc
from yunshu_gateway.wire.encoders import responses as resp_enc
from yunshu_gateway.x_yunshu import RequestInfo


def _with(path, fn):
    info = RequestInfo("r1", "POST", path)
    tok = current_request_info.set(info)
    try:
        return info, fn()
    finally:
        current_request_info.reset(tok)


def _data(frame: str) -> dict:
    return json.loads(
        next(ln for ln in frame.split("\n") if ln.startswith("data:"))[5:]
    )


def test_outside_a_tracked_request_nothing_is_stamped():
    ev = {"choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 2}}
    assert "x_yunshu" not in _data(chat_enc.to_sse(ev))
    assert streaming.stats_comment() == ""


def test_chat_usage_chunk_and_first_token():
    delta = {"choices": [{"index": 0, "delta": {"content": "a"}}]}
    usage = {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2}}

    def run():
        chat_enc.to_sse(delta)
        return _data(chat_enc.to_sse(usage))

    info, out = _with("/v1/chat/completions", run)
    assert info.t_first_chunk is not None and info.stats_sent
    assert out["x_yunshu"]["completion_tokens"] == 2
    # appended last: key order of the rest is unchanged
    assert list(out)[-1] == "x_yunshu"


def test_chat_without_usage_chunk_gets_stats_comment_before_done_once():
    def run():
        chat_enc.to_sse({"choices": [{"index": 0, "delta": {"content": "a"}}]})
        return streaming.format_openai_done(), streaming.format_openai_done()

    _, (first, second) = _with("/v1/chat/completions", run)
    assert first.startswith(": yunshu-stats ") and first.endswith("data: [DONE]\n\n")
    assert second == "data: [DONE]\n\n"


def test_anthropic_message_delta_and_responses_terminal_carry_stats_in_usage():
    delta = {"type": "message_delta", "usage": {"input_tokens": 4, "output_tokens": 5}}
    _, out = _with("/v1/messages", lambda: _data(anth.to_sse(delta)))
    assert out["usage"]["x_yunshu"]["completion_tokens"] == 5

    done = {
        "type": "response.completed",
        "response": {"usage": {"input_tokens": 4, "output_tokens": 6}},
    }
    _, out = _with("/v1/responses", lambda: _data(resp_enc.to_sse(done)))
    assert out["response"]["usage"]["x_yunshu"]["completion_tokens"] == 6


def test_an_event_stamped_upstream_is_not_stamped_twice():
    ev = {"choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 1}}

    def run():
        a = _data(chat_enc.to_sse(ev))["x_yunshu"]
        b = _data(chat_enc.to_sse(ev))["x_yunshu"]
        return a, b

    _, (a, b) = _with("/v1/chat/completions", run)
    assert a == b
