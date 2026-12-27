"""Seeded native-template round trips and malformed wires, without Hypothesis or model loads."""

import json

import pytest
from llguidance import LLMatcher

from tests.support.tool_grammar_cases import (
    FAMILIES,
    accepts,
    case,
    native_format,
    render,
    source,
)
from yunshu_engine import tool_format as tf


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("seed", range(12))
def test_native_round_trip_and_mutations(family, seed):
    schema, args = case(seed)
    tools = [{"name": "weather", "parameters": schema}]
    grammar = LLMatcher.grammar_from_lark(source(family, schema))
    text = render(family, args)
    assert accepts(grammar, text), (family, seed, text)
    calls, rest = tf.parse_tool_output(
        text, (native_format(family),), tools, record=False
    )
    assert not rest, (family, rest)
    assert [(c["name"], json.loads(c["arguments"])) for c in calls] == [
        ("weather", args)
    ]
    mutations = [
        render(family, args, duplicate=True),
        render(family, args, wrong_quote=True),
    ]
    # Raw text formats have no type/quote delimiter: the characters "7" are a string.
    if family not in ("qwen3_coder", "glm47"):
        mutations.append(render(family, args, wrong_type=True))
    sentinel = "UTF8_SENTINEL"
    byte_wire = render(family, {**args, "city": sentinel}).encode()
    assert sentinel.encode() in byte_wire
    for invalid in (
        b"\xff",
        b"\xc0\xaf",
        b"\xed\xa0\x80",
        b"\xf4\x90\x80\x80",
        b"\xc3",
    ):
        mutations.append(byte_wire.replace(sentinel.encode(), invalid, 1))
    for bad in mutations:
        if not accepts(grammar, bad):
            continue
        if isinstance(bad, bytes):
            pytest.fail(f"{family} accepts invalid UTF-8: {bad!r}")
        # Any malformed mutation the grammar admitted must still fail cleanly.
        parsed, _ = tf.parse_tool_output(
            bad, (native_format(family),), tools, record=False
        )
        assert not parsed, (family, seed, bad, parsed)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("seed", range(4))
def test_two_calls_keep_their_boundary(family, seed):
    from tests.support.tool_grammar_cases import two_calls

    schema, args = case(seed)
    grammar = LLMatcher.grammar_from_lark(source(family, schema))
    text = two_calls(family, args)
    if family != "llama3_json":  # Llama's JSON template emits one call per turn.
        assert accepts(grammar, text), (family, text)
        calls, rest = tf.parse_tool_output(
            text,
            (native_format(family),),
            [{"name": "weather", "parameters": schema}],
            record=False,
        )
        assert not rest
        assert [json.loads(c["arguments"]) for c in calls] == [
            args,
            {**args, "city": "second"},
        ]
    bad = two_calls(family, args, missing_separator=True)
    assert not accepts(grammar, bad), (family, bad)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("with_markers", [False, True])
def test_duplicate_nested_open_object_uses_last_value(family, with_markers):
    schema = {
        "type": "object",
        "properties": {
            "city": {"type": "string"},
            "days": {"type": "integer"},
            "meta": {"type": "object"},
        },
        "required": ["city", "days", "meta"],
    }
    args = {"city": "x", "days": 1, "meta": {"key": "first"}}
    text = render(family, args)
    if family == "gemma4":
        bad = text.replace(
            'key:<|"|>first<|"|>', 'key:<|"|>first<|"|>,key:<|"|>second<|"|>'
        )
    else:
        bad = text.replace('"key": "first"', '"key":"first","key":"second"')
    if with_markers:
        bad = bad.replace(
            "first", "first </parameter> </arg_value> </｜DSML｜parameter>"
        )
    assert bad != text
    grammar = LLMatcher.grammar_from_lark(source(family, schema))
    if accepts(grammar, bad):
        calls, _ = tf.parse_tool_output(
            bad,
            (native_format(family),),
            [{"name": "weather", "parameters": schema}],
            record=False,
        )
        assert [json.loads(c["arguments"]) for c in calls] == [
            {**args, "meta": {"key": "second"}}
        ], (family, bad, calls)
        from yunshu_engine.tool_call_streamer import ToolCallStreamer

        stream = ToolCallStreamer(
            (native_format(family),), tools=[{"name": "weather", "parameters": schema}]
        )
        events = [
            event for char in bad for event in stream.process_token(char)
        ] + stream.flush()
        assert [
            json.loads(event.tool_call.arguments) for event in events if event.tool_call
        ] == [{**args, "meta": {"key": "second"}}]


@pytest.mark.parametrize("family", FAMILIES)
def test_duplicate_looking_string_remains_data(family):
    schema, args = case(0)
    args["city"] = '{"key":"first","key":"second"}'
    text = render(family, args)
    grammar = LLMatcher.grammar_from_lark(source(family, schema))
    assert accepts(grammar, text)
    calls, rest = tf.parse_tool_output(
        text,
        (native_format(family),),
        [{"name": "weather", "parameters": schema}],
        record=False,
    )
    assert not rest
    assert [json.loads(c["arguments"]) for c in calls] == [args]


@pytest.mark.parametrize(
    "literal",
    [
        '{"x": 1, "x": 2}',
        '[{"x": 1, "x": 2}]',
        '{"outer": {"x": 1, "\\u0078": 2}}',
        "{True: 1, 1: 2}",
    ],
)
def test_python_nested_duplicate_keys_use_last_value(literal):
    import ast

    calls = tf.PYTHONIC.parse("[weather(meta=" + literal + ")]", None)
    assert json.loads(calls[0]["arguments"]) == json.loads(
        json.dumps({"meta": ast.literal_eval(literal)})
    )


def test_python_keys_in_separate_objects_are_independent():
    calls = tf.PYTHONIC.parse('[weather(meta=[{"x": 1}, {"x": 2}])]', None)
    assert json.loads(calls[0]["arguments"]) == {"meta": [{"x": 1}, {"x": 2}]}


@pytest.mark.parametrize(
    "value",
    [
        {"meta": [{"key": "one"}, {"key": "two"}]},
        {"city": 'literal <|"|> and {key:1,key:2}'},
    ],
)
def test_delimited_object_strings_and_separate_keys_are_preserved(value):
    args = {"city": "x", "days": 1, "note": "last", **value}
    text = render("gemma4", args)
    calls, rest = tf.parse_tool_output(text, (native_format("gemma4"),), record=False)
    assert not rest
    assert [json.loads(c["arguments"]) for c in calls] == [args]


@pytest.mark.parametrize(
    "last,schema_type",
    [
        (1, "integer"),
        (False, "boolean"),
        (None, "null"),
        ({"key": 1}, "object"),
        ([1], "array"),
    ],
)
def test_literal_quote_delimiter_with_nonstring_final_argument(last, schema_type):
    from yunshu_engine.tool_call_streamer import ToolCallStreamer

    schema, _ = case(0)
    schema["properties"]["days"] = {"type": schema_type}
    args = {"city": 'literal <|"|> and {key:1,key:2}', "days": last}
    text = render("gemma4", args)
    fmt = native_format("gemma4")
    tools = [{"name": "weather", "parameters": schema}]
    # The unconstrained reader also preserves literal native quote markers.
    calls, rest = tf.parse_tool_output(text, (fmt,), tools, record=False)
    assert not rest
    assert [json.loads(c["arguments"]) for c in calls] == [args]
    for split in range(len(text) + 1):
        stream = ToolCallStreamer((fmt,), tools=tools)
        events = (
            stream.process_token(text[:split])
            + stream.process_token(text[split:])
            + stream.flush()
        )
        assert [
            json.loads(event.tool_call.arguments) for event in events if event.tool_call
        ] == [args]
        assert not "".join(event.text for event in events)


@pytest.mark.parametrize("seed", range(6))
def test_declared_response_template_round_trip_and_duplicates(seed):
    from tests.support.template_fixtures import FixtureTokenizer
    from tests.support.tool_grammar_cases import HF
    from yunshu_engine.tool_call_grammar import ToolSpec
    from yunshu_engine.tool_family_grammar import build_native_grammar

    tokenizer = FixtureTokenizer("inkling2")
    fmt = tf.template_format(tokenizer)
    assert fmt is not None
    schema, args = case(seed)
    # This checkpoint's actual template sorts the parameter keys.
    schema["properties"] = dict(sorted(schema["properties"].items()))
    tools = [
        {"type": "function", "function": {"name": "weather", "parameters": schema}}
    ]
    text = tokenizer.apply_chat_template(
        [
            {"role": "user", "content": "x"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"function": {"name": "weather", "arguments": args}}],
            },
        ],
        tools=tools,
    )
    start = text.index(fmt.meta["header"] + "weather" + fmt.start)
    end = text.index(fmt.meta["close"], start) + len(fmt.meta["close"])
    wire = text[start:end]
    lark = build_native_grammar(
        [ToolSpec("weather", schema)], fmt, HF, only=None, parallel=True
    )
    grammar = LLMatcher.grammar_from_lark(lark)
    assert accepts(grammar, wire)
    calls, _ = tf.parse_tool_output(wire, (fmt,), tools, record=False)
    assert [json.loads(c["arguments"]) for c in calls] == [args]
    # Nested JSON objects follow the clients' last-value-wins behavior.
    bad_body = (
        '{"name":"weather","args":{"city":"x","days":1,"meta":{"key":1,"key":2}}}'
    )
    schema["properties"]["meta"] = {"type": "object"}
    grammar = LLMatcher.grammar_from_lark(
        build_native_grammar(
            [ToolSpec("weather", schema)], fmt, HF, only=None, parallel=True
        )
    )
    bad = fmt.meta["header"] + "weather" + fmt.start + bad_body + fmt.meta["close"]
    assert accepts(grammar, bad)
    calls, _ = tf.parse_tool_output(bad, (fmt,), tools, record=False)
    assert [json.loads(c["arguments"]) for c in calls] == [
        {"city": "x", "days": 1, "meta": {"key": 2}}
    ]


@pytest.mark.parametrize("family", ["hermes", "gemma4", "function_gemma"])
@pytest.mark.parametrize("first", ["first", 'first <|"|> <escape> </tool_call>'])
def test_streamed_repeated_object_members_use_last_value(family, first):
    from yunshu_engine.tool_call_streamer import ToolCallStreamer

    fmt = native_format(family)
    if family == "hermes":
        body = (
            '{"name":"weather","arguments":{"city":'
            + json.dumps(first)
            + ',"city":"second"}}'
        )
    else:
        quote = '<|"|>' if family == "gemma4" else "<escape>"
        body = f"call:weather{{city:{quote}{first}{quote},city:{quote}second{quote}}}"
    text = fmt.start + body + fmt.end
    tools = [
        {
            "name": "weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
            },
        }
    ]
    calls, _ = tf.parse_tool_output(text, (fmt,), tools, record=False)
    assert [json.loads(c["arguments"]) for c in calls] == [{"city": "second"}]
    for step in (1, 7, len(text)):
        stream = ToolCallStreamer((fmt,), tools=tools, incremental=True)
        events = [
            e
            for i in range(0, len(text), step)
            for e in stream.process_token(text[i : i + step])
        ]
        events.extend(stream.flush())
        assert not stream.broken_call
        assert [json.loads(e.tool_call.arguments) for e in events if e.tool_call] == [
            {"city": "second"}
        ]
