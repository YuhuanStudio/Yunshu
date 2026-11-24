"""ResponsesBody: the non-stream choice is the fold of the encoder's events."""

from __future__ import annotations

from yunshu_gateway.wire.encoders.responses import ResponsesBody, responses_body

_MSG = {
    "type": "message",
    "id": "m",
    "role": "assistant",
    "content": [{"type": "output_text", "text": "hi", "annotations": []}],
    "status": "completed",
}


def _events(status="completed"):
    return [
        {"type": "response.output_text.delta", "delta": "hi", "logprobs": [{"t": 1}]},
        {"type": "response.output_text.delta", "delta": "!", "logprobs": [{"t": 2}]},
        {
            "type": f"response.{status}",
            "response": {
                "status": status,
                "output": [_MSG],
                **(
                    {"incomplete_details": {"reason": "max_output_tokens"}}
                    if status == "incomplete"
                    else {}
                ),
            },
        },
    ]


def _fold(**kw):
    body = ResponsesBody(**kw)
    status = kw.pop("status", "completed")
    for e in _events(status):
        body.add(e)
    return body


def test_logprobs_land_on_the_message_part_only_when_requested():
    assert _fold(want_logprobs=True).items()[0]["content"][0]["logprobs"] == [
        {"t": 1},
        {"t": 2},
    ]
    assert "logprobs" not in _fold().items()[0]["content"][0]


def test_index_only_for_multiple_choices_and_source_untouched():
    body = _fold(index=1, multi=True)
    assert body.items()[0]["index"] == 1
    assert "index" not in _MSG


def test_object_sums_usage_and_names_incomplete_reason():
    a, b = _fold(index=0), _fold(index=1)
    a.usage, b.usage = (10, 3, 1, 4), (10, 5, 2, 0)
    b.status, b.incomplete_details = "incomplete", {"reason": "max_output_tokens"}
    out = responses_body(
        response_id="r",
        model="m",
        echo={},
        metadata=None,
        bodies=[a, b],
        status="incomplete",
    )
    assert out["usage"]["output_tokens"] == 8
    assert out["usage"]["output_tokens_details"]["reasoning_tokens"] == 3
    assert out["incomplete_details"] == {"reason": "max_output_tokens"}
    assert len(out["output"]) == 2
