"""The tool-call names moved to arch/formats/tool_call_names.py keep the old behaviour.

Expected values are frozen from the code at HEAD before the move (``detect_style`` and the streamer's whole-message
prefixes), not recomputed from the new table.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from yunshu_engine import tool_format as tf
from yunshu_engine.arch import formats
from yunshu_engine.tool_call_grammar import detect_style
from yunshu_engine.tool_call_streamer import ToolCallStreamer

# (chat_template, name_or_path) -> detect_style result at HEAD
DETECT_ORACLE = [
    (("<tool_call><function=x>", "qwen3"), "xml"),
    (('<tool_call>{"name": 1}', "qwen3"), "json"),
    (("<tool_call><arg_key>", "qwen3"), None),
    (('<tool_call>"name"', "zai-org/GLM-4.7"), None),
    (('<tool_call>"name"', "Qwen/Qwen3"), "json"),
    (('<tool_call>"name"', "GLM-5"), None),
    (('<tool_call>"name"', ""), "json"),
    (("<tool_call>'name'", "x"), "json"),
    (('<tool_call>"name"', None), "json"),
    (('<tool_call>"name"', "Mglmx"), None),
    (("<tool_call>plain", "glm"), None),
    (('no marker "name"', "glm"), None),
    ((None, "glm"), None),
    (('<tool_call>"name"<arg_key>', "Qwen"), None),
]

# tool names are the call prefixes only for the whole-message pythonic format; frozen at HEAD
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {"name": "add", "parameters": {"type": "object", "properties": {}}},
    },
]
PREFIX_ORACLE = [
    ([tf.PYTHONIC], ["[", "<|python_tag|>", "get_weather(", "add("]),
    ([tf.LLAMA_JSON], ["{", "<|python_tag|>"]),
    ([tf.GLM], []),
    ([tf.PYTHONIC_TAGGED], []),
    ([tf.HERMES], []),
    ([tf.PYTHONIC, tf.HERMES], ["[", "<|python_tag|>", "get_weather(", "add("]),
]


@pytest.mark.parametrize(("inputs", "expected"), DETECT_ORACLE)
def test_detect_style_matches_head(inputs, expected):
    template, name = inputs
    tok = SimpleNamespace(chat_template=template, name_or_path=name)
    assert detect_style(tok) == expected


@pytest.mark.parametrize(("fmts", "expected"), PREFIX_ORACLE)
def test_streamer_whole_prefixes_match_head(fmts, expected):
    assert list(ToolCallStreamer(formats=fmts, tools=TOOLS)._whole_prefixes) == expected


def test_no_tools_keeps_the_static_prefixes():
    assert list(
        ToolCallStreamer(formats=[tf.PYTHONIC], tools=None)._whole_prefixes
    ) == ["[", "<|python_tag|>"]


def test_table_and_hints_hold_the_names():
    assert formats.table("tool_call_names")["prefix_call_names"] == {"llama3_pythonic"}
    assert formats.match("tool_call_names", "zai-org/glm-4.7") == "glm47"
    assert formats.match("tool_call_names", "qwen3") is None
    assert formats.match("tool_call_names", "") is None
