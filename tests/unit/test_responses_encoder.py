"""ResponsesEncoder: the order of a reasoning + text + call stream, and the ASCII rule of reasoning frames."""

from yunshu_gateway.wire.encoders.responses import ResponsesEncoder, to_sse
from yunshu_gateway.wire.events import Event, OutputState


def _enc(calls=None):
    return ResponsesEncoder(
        response_id="resp-1",
        model="m",
        resolve_calls=lambda text, fin, stop: (calls, text),
        format_logprobs=lambda ev: None,
        seal=lambda text: {},
        cancelled=lambda: False,
        truncated=("length",),
    )


def test_reasoning_then_text_then_completed():
    enc, st = _enc(), OutputState()
    out = enc.start()
    st.thinking, st.text = "hm", "ok"
    out += enc.feed(Event("reasoning", "hm", None, False, raw="hm"), st)
    out += enc.feed(Event("text", "ok", None, False, False, True, raw="ok"), st)
    st.finish_reason = "stop"
    out += enc.finish(st)
    kinds = [e["type"] for e in out]
    assert kinds[:2] == ["response.created", "response.in_progress"]
    assert kinds.index("response.reasoning_summary_text.done") < kinds.index(
        "response.output_text.delta"
    )
    assert kinds[-1] == "response.completed" and enc.terminal_status == "completed"
    assert [i["type"] for i in enc.final_output] == ["reasoning", "message"]
    assert [e["sequence_number"] for e in out if "sequence_number" in e] == sorted(
        e["sequence_number"] for e in out if "sequence_number" in e
    )


def test_reasoning_frames_are_ascii_escaped_and_text_frames_are_not():
    enc = _enc()
    delta = {"type": "response.reasoning_summary_text.delta", "delta": "中"}
    text = {"type": "response.output_text.delta", "delta": "中"}
    assert "\\u4e2d" in to_sse(delta) and "中" in to_sse(text)
    assert enc.next_seq() == 1


def test_length_is_incomplete_and_abort_closes_with_failed():
    enc, st = _enc(), OutputState()
    st.finish_reason = "length"
    assert enc.finish(st)[-1]["type"] == "response.incomplete"
    enc2 = _enc()
    kinds = [e["type"] for e in enc2.abort("server_error", "boom")]
    assert kinds == ["response.created", "response.in_progress", "response.failed"]
