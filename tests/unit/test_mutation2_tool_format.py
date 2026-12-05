"""Mutation-survivor kills, round 2 (MUTATION2_1127): tool-call parsing (yunshu_engine/tool_format.py)."""

from __future__ import annotations

from types import SimpleNamespace

from yunshu_engine import tool_format as tf

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "Read",
            "parameters": {
                "type": "object",
                "properties": {"file_path": {"type": "string"}},
            },
        },
    }
]


def test_loose_tag_is_read_only_for_a_tool_the_request_declared():
    assert tf._parse_loose_tag("<Foo><parameter=a>1</parameter>", TOOLS) == []
    assert tf._parse_loose_tag("plain text", TOOLS) == []
    assert tf._parse_loose_tag("<Read><parameter=file_path>/x</parameter>", TOOLS) == [
        {"name": "Read", "arguments": '{"file_path": "/x"}'}
    ]


def test_json_fence_needs_both_fences_and_only_skips_a_json_tag():
    assert tf._json_fence('```json {"a": 1}') is None  # no closing fence
    assert tf._json_fence('{"a": 1}```') is None  # no opening fence
    # long enough, but no json tag: nothing skipped
    assert tf._json_fence('```{"a": 1}```') == '{"a": 1}'
    assert tf._json_fence('```json{"a": 1}```') == '{"a": 1}'


def test_fence_inner_skips_exactly_the_json_tag():
    assert tf._fence_inner('```json{"a":1}```', 0) == '{"a":1}'
    assert tf._fence_inner('```{"a":1}```', 0) == '{"a":1}'
    assert tf._fence_inner('```json{"a":1}', 0) is None


def test_empty_string_arguments_are_an_empty_object():
    assert tf._call("f", "   ") == {"name": "f", "arguments": "{}"}


def test_tidy_collapses_only_runs_of_three_or_more_newlines():
    assert tf._tidy("a\n\n\n\nb\n") == "a\n\nb"
    assert tf._tidy("a\n\nb") == "a\n\nb"


def test_call_markup_that_is_prose_stays_visible_and_the_scan_moves_on():
    formats = tf.tool_formats(None)
    assert tf.parse_tool_output(
        "Use <tool_call>hello world</tool_call> now", formats, TOOLS, record=False
    ) == (
        [],
        "Use <tool_call>hello world</tool_call> now",
    )
    text = 'x <tool_call>hello world</tool_call> y <tool_call>{"name":"Read","arguments":{"file_path":"/a"}}</tool_call> z'
    calls, rest = tf.parse_tool_output(text, formats, TOOLS, record=False)
    assert calls == [{"name": "Read", "arguments": '{"file_path": "/a"}'}]
    assert rest == "x <tool_call>hello world</tool_call> y  z"


def test_template_with_function_tags_is_not_taken_for_a_json_tool_call_template():
    json_style = SimpleNamespace(
        chat_template='<tool_call>{"name": n, "arguments": a}</tool_call>',
        name_or_path="x",
    )
    xml_style = SimpleNamespace(
        chat_template="<tool_call><function=n><parameter=a>v</parameter></function></tool_call> arguments",
        name_or_path="x",
    )
    assert tf.native_format(json_style) is tf.HERMES
    assert tf.native_format(xml_style) not in (tf.HERMES, tf.GLM)
