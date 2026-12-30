"""MiniCPM 5's tool grammar: the family the checkpoint's own template teaches, spelled the way it spells.

The MiniCPM5-2B chat template writes ``<function name="X"><param name="k">v</param></function>`` and mlx-vlm
names that parser ``minicpm5``. The family table had no ``minicpm5`` row, so every required or forced tool call
on that model answered 400 ``tool grammar cannot compile`` (``ValueError: unsupported native grammar: minicpm5``).
Checked here: the grammar compiles under llguidance, it is the checkpoint's envelope and no other, and a call it
admits reads back through the same MiniCPM 5 reader the engine uses for unconstrained output.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from yunshu_engine import tool_format as tf
from yunshu_engine.arch import formats
from yunshu_engine.tool_call_grammar import ToolSpec
from yunshu_engine.tool_family_grammar import build_native_grammar

llguidance = pytest.importorskip("llguidance")

FAMILY = "minicpm5"
SCHEMA = {
    "type": "object",
    "properties": {
        "city": {"type": "string"},
        "days": {"type": "integer"},
        "unit": {"enum": ["c", "f"]},
    },
    "required": ["city", "days"],
    "additionalProperties": False,
}
SPECS = [ToolSpec("weather", SCHEMA)]
TOOLS = [{"type": "function", "function": {"name": "weather", "parameters": SCHEMA}}]
PLAIN = SimpleNamespace(convert_tokens_to_ids=lambda t: None)
FORMAT = SimpleNamespace(name=FAMILY, start="<function", end="</function>", meta={})


def _grammar(**kwargs) -> str:
    return build_native_grammar(SPECS, FORMAT, PLAIN, **kwargs)


def test_the_table_names_the_family():
    assert formats.table("tool_family_shapes")[FAMILY] == {
        "call": "param_call",
        "start": "call",
    }


def test_a_required_call_compiles():
    grammar = _grammar(only="weather", parallel=False)
    matcher = llguidance.LLMatcher
    assert not matcher.validate_grammar(matcher.grammar_from_lark(grammar))


def test_the_grammar_is_the_checkpoints_envelope():
    grammar = _grammar(only="weather", parallel=False)
    call = grammar.splitlines()[4].replace('\\"', '"')
    assert call.startswith('call_0: "<function name="weather">"')
    assert '"<param name="city">"' in call
    assert '"<param name="days">"' in call
    assert call.endswith('"</function>"')
    # the optional parameter may be left out, the two required ones may not
    assert '("<param name="unit">' in call


def test_a_parallel_reply_stacks_functions_without_a_separator():
    grammar = _grammar(only="weather", parallel=True)
    assert "start: call call*" in grammar.splitlines()[2]


def test_a_call_the_grammar_writes_reads_back():
    fmt = tf._upstream(FAMILY)
    assert fmt is not None and fmt.name == FAMILY
    body = (
        '<function name="weather"><param name="city">Taipei</param>'
        '<param name="days">3</param><param name="unit">c</param></function>'
    )
    calls = fmt.parse(body, TOOLS)
    assert [(c["name"], c["arguments"]) for c in calls] == [
        ("weather", '{"city": "Taipei", "days": 3, "unit": "c"}')
    ]


def test_a_family_the_table_does_not_name_still_refuses():
    with pytest.raises(ValueError, match="unsupported native grammar: nope"):
        build_native_grammar(
            SPECS,
            SimpleNamespace(name="nope", start="", end="", meta={}),
            PLAIN,
            only=None,
            parallel=False,
        )
