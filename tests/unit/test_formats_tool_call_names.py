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


def _declared(*names: str) -> list[dict]:
    return [
        {"type": "function", "function": {"name": n, "parameters": {}}} for n in names
    ]


class TestSeparatorNameMapping:
    """A model-emitted tool name with "." / "/" separators maps to the unique declared tool
    whose canonical form matches (rapid-mlx 2b936976); exact names win; ambiguous or unknown
    names are still dropped."""

    def test_dot_separator_maps_to_the_unique_declared_tool(self):
        calls = [{"name": "get.weather", "arguments": "{}"}]
        kept = tf._only_declared(calls, _declared("get_weather"))
        assert [c["name"] for c in kept] == ["get_weather"]
        assert calls[0]["name"] == "get.weather"  # the caller's list is not mutated

    def test_slash_separator_maps(self):
        kept = tf._only_declared(
            [{"name": "fs/read", "arguments": "{}"}], _declared("fs_read")
        )
        assert [c["name"] for c in kept] == ["fs_read"]

    def test_exact_name_wins_over_normalization(self):
        kept = tf._only_declared(
            [{"name": "get.weather", "arguments": "{}"}],
            _declared("get_weather", "get.weather"),
        )
        assert [c["name"] for c in kept] == ["get.weather"]

    def test_ambiguous_mapping_is_dropped(self):
        # "get/weather" canonicalizes to get_weather, and the declared "get.weather"
        # canonicalizes to the same form — two candidates, the call is dropped.
        kept = tf._only_declared(
            [{"name": "get/weather", "arguments": "{}"}],
            _declared("get_weather", "get.weather"),
        )
        assert kept == []

    def test_unknown_name_still_dropped(self):
        kept = tf._only_declared(
            [{"name": "no_such_tool", "arguments": "{}"}], _declared("get_weather")
        )
        assert kept == []

    def test_no_declared_tools_filters_nothing(self):
        calls = [{"name": "whatever.name", "arguments": "{}"}]
        assert tf._only_declared(calls, None) == calls
