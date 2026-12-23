"""A MiniMax-M3 value that writes the elements' own mark is never run shortened or reshaped (B-438).
The mark is ordinary text to the model (``special: false`` in the tokenizer config)."""

from __future__ import annotations

import json

import pytest

from yunshu_engine import tool_format as tf

N = "]<]minimax[>["
TOOLS = [
    {
        "name": "Write",
        "parameters": {
            "type": "object",
            "properties": {
                "content": {"type": "string"},
                "path": {"type": "string"},
                "tags": {"type": "array", "items": {"type": "string"}},
            },
        },
    }
]


def _calls(body):
    fmt = tf._upstream("minimax_m3")
    if fmt is None:
        pytest.skip("minimax_m3 parser is not installed")
    text = (
        f'{N}<tool_call>\n{N}<invoke name="Write">{body}{N}</invoke>\n{N}</tool_call>'
    )
    calls, _ = tf.parse_tool_output(text, (fmt,), TOOLS)
    return [json.loads(c["arguments"]) for c in calls or []]


def _arg(name, value):
    return f"{N}<{name}>{value}{N}</{name}>"


def test_plain_and_array_values_are_read():
    body = _arg("content", "x\ny") + _arg("tags", _arg("item", "a") + _arg("item", "b"))
    [got] = _calls(body)
    assert got["content"] == "x\ny" and got["tags"] == ["a", "b"]


@pytest.mark.parametrize(
    "value",
    [
        f"x {N}</content> y",
        f"x {N}</invoke> y",
        f"x {N}</tool_call> y",
        f"x {N}<path>z{N}</path> y",
        f"{N}<b>q{N}</b>",
        f"a{N}</content>{N}<content>b",
        f"x {N} y",
    ],
)
def test_a_value_that_writes_the_mark_drops_the_call(value):
    assert _calls(_arg("content", value) + _arg("path", "/a")) == []
