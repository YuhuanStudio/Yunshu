"""video fake-success, kv pressure-eviction abort, Responses function_call item.

(HIGH): the native video pipeline stored the weights DICT in self._model (truthy but NOT
  callable), so _denoise's `callable()` guard silently ran the placeholder velocity while the
  result method reported a successful "wan_native_*" → the router returned HTTP 200 with
  garbage (its 503 guard trips only on "fallback" in method). Tag the method ".._placeholder_
  fallback" when no callable transformer ran; the streaming native path falls back too.
response.output_item.added for a function_call omitted call_id/name/arguments.
"""

from __future__ import annotations


def test_function_call_item_carries_fields():
    import json

    from yunshu_gateway.wire.encoders.responses import (
        format_responses_output_item_added,
    )

    out = format_responses_output_item_added(
        "resp_1",
        "m",
        item_id="fc-1",
        output_index=1,
        item_type="function_call",
        call_id="call_abc",
        name="get_weather",
        arguments='{"city":"SF"}',
    )
    data = json.loads(out.split("data: ", 1)[1])
    item = data["item"]
    assert item["type"] == "function_call"
    assert item["call_id"] == "call_abc"
    assert item["name"] == "get_weather"
    assert item["arguments"] == '{"city":"SF"}'
    # message items are unaffected
    out_m = format_responses_output_item_added(
        "r", "m", item_id="msg-1", item_type="message"
    )
    assert json.loads(out_m.split("data: ", 1)[1])["item"]["type"] == "message"
