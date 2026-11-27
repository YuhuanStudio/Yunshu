"""Kill tests for yunshu_engine/tool_format.py survivors (hk-mut-engine)."""

import json
from types import SimpleNamespace

from yunshu_engine import tool_format as tf

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "Read",
            "parameters": {
                "type": "object",
                "properties": {"meta": {"description": "free-form value"}},
            },
        },
    }
]


def test_json_message_decodes_back_to_back_calls_separated_by_spaces():  # 80
    body = (
        '{"name": "Read", "arguments": {"meta": "a"}} '
        '{"name": "Read", "arguments": {"meta": "b"}}'
    )
    calls = tf._parse_json_message(body, TOOLS)
    assert [c["arguments"] for c in calls] == ['{"meta": "a"}', '{"meta": "b"}']


def test_untyped_string_argument_stays_text_for_a_body_without_arg_key(
    monkeypatch,
):  # 72
    # A body that is neither a JSON object nor carries <arg_key> markup: its scalar
    # string values stay text. The mutant treats the body as XML and decodes the JSON-looking value.
    fake = SimpleNamespace(
        tool_call_start="<tool_call>",
        tool_call_end="</tool_call>",
        parse_tool_call=lambda body, tools: [
            {"name": "Read", "arguments": {"meta": '{"a": 1}'}}
        ],
    )
    monkeypatch.setattr(tf, "_load_module", lambda name: fake)
    fmt = tf._upstream("fake_parser")
    assert fmt is not None
    calls = fmt.parse("Read whatever", TOOLS)
    assert json.loads(calls[0]["arguments"]) == {"meta": '{"a": 1}'}


def test_native_format_xml_arg_value_template_is_glm():  # 82
    tok = SimpleNamespace(
        chat_template="<tool_call><arg_value>x</arg_value></tool_call> arguments",
        name_or_path="x",
    )
    assert tf.native_format(tok) is tf.GLM


def test_record_counts_a_failed_parse_only_when_one_happened(monkeypatch):  # 87
    seen = []
    monkeypatch.setattr(
        tf, "record_tool_outcome", lambda calls, failed: seen.append((calls, failed))
    )
    tf.parse_tool_output(
        "plain prose with no markup", tf.tool_formats(None), TOOLS, record=True
    )
    assert seen == [(0, 0)]
