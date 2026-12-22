"""Kill tests for surviving mutants in wire/encoders/responses.py (scratch, mutation triage)."""

from yunshu_gateway.wire.encoders.responses import (
    ResponsesBody,
    ResponsesEncoder,
    responses_completed_event,
    responses_content_part_done_event,
    responses_created_event,
    responses_failed_event,
    responses_in_progress_event,
    responses_incomplete_event,
    responses_output_item_added_event,
    responses_output_item_done_event,
    responses_text_done_event,
    to_sse,
)
from yunshu_gateway.wire.events import Event, OutputState


def _enc(cancelled=lambda: False):
    return ResponsesEncoder(
        response_id="resp-1",
        model="m",
        resolve_calls=lambda text, fin, stop: (None, text),
        format_logprobs=lambda ev: None,
        seal=lambda text: {},
        cancelled=cancelled,
        truncated=("length",),
    )


def _types(events):
    return [e["type"] for e in events]


# ---- builder defaults ----------------------------------------------------------------------
def test_created_and_in_progress_default_sequence_numbers():
    assert responses_created_event("r", "m")["sequence_number"] == 0
    assert responses_in_progress_event("r", "m")["sequence_number"] == 1


def test_text_done_and_item_done_default_output_index_zero():
    assert responses_text_done_event("t", "i")["output_index"] == 0
    assert responses_output_item_done_event("i")["output_index"] == 0


def test_content_part_done_defaults():
    ev = responses_content_part_done_event("i")
    assert (ev["output_index"], ev["content_index"], ev["sequence_number"]) == (0, 0, 0)


def test_failed_event_default_shape():
    ev = responses_failed_event("r", "m")
    assert ev["sequence_number"] == 0
    assert ev["response"]["error"] == {
        "code": "server_error",
        "message": "An internal error occurred",
    }
    assert "usage" not in ev["response"]  # no tokens reported -> no usage object


def test_incomplete_event_default_shape():
    ev = responses_incomplete_event("r", "m")
    assert ev["sequence_number"] == 0
    assert ev["response"]["incomplete_details"] == {"reason": "max_output_tokens"}
    assert ev["response"]["usage"]["input_tokens"] == 0


def test_function_call_item_without_call_id_has_empty_string():
    ev = responses_output_item_added_event(
        "r", "m", "fc1", item_type="function_call", call_id=None, name=None
    )
    assert ev["item"]["call_id"] == "" and ev["item"]["name"] == ""


# ---- completed usage total ------------------------------------------------------------------
def test_completed_total_tokens_prefers_explicit_total_else_sum():
    ev = responses_completed_event(
        "r", "m", [], input_tokens=3, output_tokens=2, total_tokens=10
    )
    assert ev["response"]["usage"]["total_tokens"] == 10
    ev0 = responses_completed_event("r", "m", [], input_tokens=3, output_tokens=2)
    assert ev0["response"]["usage"]["total_tokens"] == 5


# ---- SSE ascii rule --------------------------------------------------------------------------
def test_reasoning_summary_events_are_ascii_escaped():
    ev = {"type": "response.reasoning_summary_text.delta", "delta": "中"}
    assert "\\u4e2d" in to_sse(ev)


def test_non_reasoning_event_carrying_reasoning_item_is_not_ascii_escaped():
    ev = {
        "type": "response.output_item.added",
        "item": {"type": "reasoning"},
        "x": "中",
    }
    assert "中" in to_sse(ev)


# ---- stream encoder -----------------------------------------------------------------------------
def test_reasoning_summary_delta_event_is_exact():
    enc, st = _enc(), OutputState()
    enc.start()  # seq 1, 2
    out = enc.feed(Event("reasoning", "hm", None, False, raw="hm"), st)
    delta = [e for e in out if e["type"] == "response.reasoning_summary_text.delta"]
    assert delta == [
        {
            "type": "response.reasoning_summary_text.delta",
            "item_id": enc.rs_id,
            "output_index": 0,
            "summary_index": 0,
            "delta": "hm",
            "sequence_number": 5,
        }
    ]


def test_streamed_text_that_is_not_whitespace_opens_the_message_item():
    enc, st = _enc(), OutputState()
    enc.start()
    out = enc.feed(Event("text", "hi", None, False, False, True, raw="hi"), st)
    assert "response.output_text.delta" in _types(out)
    assert any(e.get("delta") == "hi" for e in out)


def test_flushed_plain_text_is_emitted_as_a_delta():
    enc, st = _enc(), OutputState()
    enc.start()
    out = enc.feed(Event("text", "hi", None, False, True, False, raw="hi"), st)
    assert [
        e.get("delta") for e in out if e["type"] == "response.output_text.delta"
    ] == ["hi"]


def test_abort_closes_open_content_part_with_exact_fields():
    enc, st = _enc(), OutputState()
    st.text = "hi"
    enc.start()
    enc.feed(Event("text", "hi", None, False, False, True, raw="hi"), st)
    out = enc.abort("server_error", "x")
    (part_done,) = [e for e in out if e["type"] == "response.content_part.done"]
    assert part_done["item_id"] == enc.msg_id
    assert part_done["output_index"] == 0
    assert part_done["content_index"] == 0
    assert part_done["part"] == {"type": "output_text", "text": "hi", "annotations": []}
    seqs = [e["sequence_number"] for e in out if "sequence_number" in e]
    assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)


def _finish(cancelled, finish_reason):
    enc, st = _enc(cancelled=lambda: cancelled), OutputState()
    enc.start()
    st.text = "hi"
    enc.feed(Event("text", "hi", None, False, False, True, raw="hi"), st)
    st.finish_reason = finish_reason
    return enc.finish(st)


def test_engine_stop_while_not_cancelled_is_a_failure():
    assert "response.failed" in _types(_finish(False, "abort"))


def test_engine_stop_while_cancelled_is_cancelled_not_failed():
    out = _finish(True, "abort")
    assert "response.failed" not in _types(out)
    (inc,) = [e for e in out if e["type"] == "response.incomplete"]
    assert inc["response"]["incomplete_details"] == {"reason": "cancelled"}


def test_normal_stop_completes():
    assert _types(_finish(False, "stop"))[-1] == "response.completed"


# ---- folded body ----------------------------------------------------------------------------------
def test_fresh_body_usage_is_zero():
    assert ResponsesBody().usage == (0, 0, 0, 0)


def test_reasoning_text_is_joined_from_summary_parts():
    body = ResponsesBody()
    body.add(
        {
            "type": "response.completed",
            "response": {
                "output": [
                    {
                        "type": "reasoning",
                        "id": "rs",
                        "summary": [{"type": "summary_text", "text": "hm"}],
                    }
                ],
                "status": "completed",
            },
        }
    )
    assert body.reasoning == "hm"


def test_message_logprobs_attach_to_message_item_only():
    body = ResponsesBody(want_logprobs=True)
    body.add({"type": "response.output_text.delta", "logprobs": [{"token": "a"}]})
    body.add(
        {
            "type": "response.completed",
            "response": {
                "output": [
                    {
                        "type": "message",
                        "id": "m1",
                        "content": [
                            {"type": "output_text", "text": "a", "annotations": []}
                        ],
                    }
                ],
                "status": "completed",
            },
        }
    )
    (item,) = body.items()
    assert item["content"][0]["logprobs"] == [{"token": "a"}]


def test_reasoning_item_gets_no_index_when_not_multi():
    body = ResponsesBody(index=3, multi=False)
    body.add(
        {
            "type": "response.completed",
            "response": {
                "output": [{"type": "reasoning", "id": "rs", "summary": []}],
                "status": "completed",
            },
        }
    )
    assert "index" not in body.items()[0]


def test_failed_event_usage_only_when_tokens_given_and_defaults_are_zero_detail():
    ev = responses_failed_event("r", "m", input_tokens=3, output_tokens=2)
    assert ev["response"]["usage"] == {
        "input_tokens": 3,
        "output_tokens": 2,
        "total_tokens": 0,
    }


def test_incomplete_default_usage_is_all_zero():
    usage = responses_incomplete_event("r", "m")["response"]["usage"]
    assert (
        usage["input_tokens"] == 0
        and usage["output_tokens"] == 0
        and usage["total_tokens"] == 0
    )
    assert usage["output_tokens_details"] == {"reasoning_tokens": 0}
    assert usage["input_tokens_details"]["cached_tokens"] == 0


def test_abort_content_part_done_literal_fields_exact():
    enc, st = _enc(), OutputState()
    st.text = "hi"
    enc.start()
    enc.feed(Event("text", "hi", None, False, False, True, raw="hi"), st)
    (pd,) = [
        e
        for e in enc.abort("server_error", "x")
        if e["type"] == "response.content_part.done"
    ]
    assert (pd["output_index"], pd["content_index"]) == (0, 0)


def test_incomplete_default_reasoning_and_cached_are_zero_when_tokens_present():
    usage = responses_incomplete_event("r", "m", input_tokens=5, output_tokens=5)[
        "response"
    ]["usage"]
    assert usage["output_tokens_details"]["reasoning_tokens"] == 0
    assert usage["input_tokens_details"]["cached_tokens"] == 0


def test_incomplete_total_tokens_prefers_explicit_total_else_sum():
    ev = responses_incomplete_event(
        "r", "m", input_tokens=3, output_tokens=2, total_tokens=10
    )
    assert ev["response"]["usage"]["total_tokens"] == 10
    ev0 = responses_incomplete_event("r", "m", input_tokens=3, output_tokens=2)
    assert ev0["response"]["usage"]["total_tokens"] == 5
