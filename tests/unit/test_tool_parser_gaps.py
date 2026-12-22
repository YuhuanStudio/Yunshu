"""Parser cases a mutation pass found untested (B-477): ids of many calls, arguments the schema does
not name, several calls in a whole-message reply, a call that ends on ``]``."""

from __future__ import annotations

import json

from yunshu_engine import tool_format as tf
from yunshu_engine.tool_call_streamer import ToolCallStreamer

TOOLS = [
    {
        "name": "f",
        "parameters": {"type": "object", "properties": {"a": {"type": "integer"}}},
    }
]


def _run(chunks, formats=None):
    st = ToolCallStreamer(formats or (tf.HERMES,), tools=TOOLS)
    outs = [o for c in chunks for o in st.process_token(c)]
    outs += st.flush()
    return [o.tool_call for o in outs if o.tool_call]


def _call(i):
    return f'<tool_call>{{"name": "f", "arguments": {{"a": {i}}}}}</tool_call>'


def test_every_call_of_a_long_reply_has_its_own_id():
    calls = _run(["".join(_call(i) for i in range(20))])
    assert [json.loads(c.arguments)["a"] for c in calls] == list(range(20))
    assert len({c.id for c in calls}) == 20


def test_arguments_the_schema_does_not_name_are_kept():
    text = '<tool_call>{"name": "f", "arguments": {"a": "1", "extra": {"k": 2}}}</tool_call>'
    (call,) = _run([text])
    assert json.loads(call.arguments) == {"a": 1, "extra": {"k": 2}}


def test_a_whole_message_reply_delivers_every_call():
    text = '{"name": "f", "arguments": {"a": 1}}\n{"name": "f", "arguments": {"a": 2}}'
    for chunks in ([text], list(text)):
        calls = _run(chunks, (tf.JSON_MESSAGE,))
        assert [json.loads(c.arguments) for c in calls] == [{"a": 1}, {"a": 2}]


def test_a_call_list_that_ends_on_a_bracket_of_its_own_is_delivered_at_once():
    st = ToolCallStreamer((tf.MISTRAL,), tools=TOOLS)
    st.process_token('[TOOL_CALLS][{"name": "f", "arguments": {"a": 1}}')
    (call,) = [o.tool_call for o in st.process_token("]") if o.tool_call]
    assert json.loads(call.arguments) == {"a": 1}
