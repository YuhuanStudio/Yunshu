"""Mutation-survivor kills for tool-call streaming, format scanning and argument typing (MUTATION_1126)."""

from __future__ import annotations

import json

from yunshu_engine.tool_arguments import (
    arguments_json,
    coerce_tool_arguments,
    tool_schemas,
)
from yunshu_engine.tool_call_streamer import ToolCallStreamer
from yunshu_engine.tool_format import ToolFormat, fallback_formats, next_start

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
            },
        },
    }
]
CALL = '<tool_call>{"name": "get_weather", "arguments": {"city": "Oslo", "days": "3"}}</tool_call>'


def _run(text, step=3, **kw):
    st = ToolCallStreamer(fallback_formats(), tools=TOOLS, **kw)
    outs = []
    for i in range(0, len(text), step):
        outs += st.process_token(text[i : i + step])
    outs += st.flush()
    return "".join(o.text for o in outs), [o.tool_call for o in outs if o.tool_call]


def test_max_calls_is_an_inclusive_cap():
    _, calls = _run(CALL + CALL, max_calls=1)
    assert len(calls) == 1
    _, calls = _run(CALL + CALL, max_calls=2)
    assert len(calls) == 2


def test_flush_releases_a_held_partial_marker_as_text():
    text, calls = _run("hello <tool_ca")
    assert calls == [] and text == "hello <tool_ca"


def test_streamed_arguments_are_typed_by_the_schema():
    _, calls = _run(CALL)
    assert json.loads(calls[0].arguments) == {"city": "Oslo", "days": 3}


def test_undeclared_tool_markup_is_dropped_not_shown():
    other = CALL.replace("get_weather", "get_unknown")
    text, calls = _run("a " + other + " b")
    assert calls == []
    assert "get_unknown" not in text and "<tool_call>" not in text


def _fmt(name, start):
    return ToolFormat(name=name, start=start, end="</x>", parse=lambda body, tools: [])


def test_next_start_takes_the_earliest_marker():
    formats = [_fmt("late", "<b>"), _fmt("early", "<a>")]
    at, marker, group = next_start("x <a> y <b>", formats)
    assert (at, marker) == (2, "<a>") and [f.name for f in group] == ["early"]


def test_next_start_prefers_the_longer_marker_at_the_same_index():
    formats = [_fmt("short", "<a>"), _fmt("long", "<a>b")]
    at, marker, group = next_start("<a>b rest", formats)
    assert (at, marker) == (0, "<a>b") and [f.name for f in group] == ["long"]
    at, marker, _ = next_start("<a>b rest", formats[::-1])
    assert marker == "<a>b"


SCHEMAS = tool_schemas(
    [
        {
            "name": "f",
            "parameters": {
                "type": "object",
                "properties": {
                    "xs": {"type": "array", "items": {"type": "integer"}},
                    "n": {"type": "integer"},
                    "city": {"type": "string"},
                },
            },
        }
    ]
)


def test_array_items_are_coerced():
    out = coerce_tool_arguments("f", '{"xs": ["1", "2"]}', SCHEMAS)
    assert json.loads(out) == {"xs": [1, 2]}


def test_arguments_needing_no_change_come_back_byte_identical():
    raw = '{"n":   1,  "city": "x"}'
    assert coerce_tool_arguments("f", raw, SCHEMAS) == raw


def test_coerced_arguments_keep_non_ascii_text_unescaped():
    out = coerce_tool_arguments("f", '{"n": "3", "city": "台北"}', SCHEMAS)
    assert "台北" in out and json.loads(out) == {"n": 3, "city": "台北"}


def test_arguments_json_wire_forms():
    assert arguments_json(None) == "{}"
    assert arguments_json('{"a": 1}') == '{"a": 1}'
    assert arguments_json({"a": "é"}) == '{"a": "é"}'
