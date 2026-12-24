"""Forced tool_choice on Gemma 4: the native call grammar accepts what the chat template renders and blocks the rest.

Gemma 4 spells a call ``<|tool_call>call:NAME{key:value,...}<tool_call|>`` (strings in ``<|"|>``, keys sorted). Before the
grammar existed every forced choice on Gemma was a 400 ("Cannot guarantee forced tool_choice"). Skipped when the
tokenizer is not on disk.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("llguidance")
pytest.importorskip("transformers")

from tests.support.model_paths import model_dir  # noqa: E402
from yunshu_engine import tool_call_grammar as tcg  # noqa: E402

TOKENIZER = model_dir("gemma-4-e2b-it-4bit")  # the same tokenizer as e4b, 3 GB

SCHEMA = {
    "type": "object",
    "properties": {
        "city": {"type": "string"},
        "n": {"type": "integer"},
        "ok": {"type": "boolean"},
        "tags": {"type": "array", "items": {"type": "string"}},
        "o": {
            "type": "object",
            "properties": {"k": {"type": "string"}},
            "required": ["k"],
        },
        "unit": {"type": "string", "enum": ["c", "f"]},
        "x": {"type": "number"},
    },
    "required": ["city", "n"],
}
TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "parameters": SCHEMA}},
    {
        "type": "function",
        "function": {"name": "ping", "parameters": {"type": "object"}},
    },
]


@pytest.fixture(scope="module")
def tok():
    if not TOKENIZER.exists():
        pytest.skip("gemma-4 tokenizer not available")
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(TOKENIZER))


@pytest.fixture(scope="module")
def grammar(tok):
    g = tcg.compile_tool_grammar(
        TOOLS, tok, len(tok), tool_choice="required", parallel=True
    )
    assert g is not None, "forced Gemma 4 tool grammar did not compile"
    return g


def render(tok, name, args):
    msgs = [
        {"role": "user", "content": "x"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"type": "function", "function": {"name": name, "arguments": args}}
            ],
        },
    ]
    text = tok.apply_chat_template(msgs, tokenize=False)
    return text[text.index("<|tool_call>") : text.index("<tool_call|>") + 12]


def accepted(grammar, ids):
    guide = grammar.guide()
    for i, t in enumerate(ids):
        row = guide.mask()
        if row is not None and not (int(row[t // 32]) >> (t % 32)) & 1:
            return i
        guide.feed(t)
    return None


@pytest.mark.parametrize(
    "name,args",
    [
        ("get_weather", {"city": "Paris", "n": 3}),
        (
            "get_weather",
            {
                "city": "a, b {c}\nline",
                "n": -2,
                "ok": True,
                "tags": ["a", "b"],
                "o": {"k": "v"},
                "unit": "c",
                "x": 1.5,
            },
        ),
        ("get_weather", {"city": "", "n": 0, "tags": []}),
        ("ping", {}),
    ],
)
def test_template_rendered_calls_are_accepted(tok, grammar, name, args):
    ids = tok.encode(render(tok, name, args), add_special_tokens=False)
    assert accepted(grammar, ids) is None


@pytest.mark.parametrize(
    "text",
    [
        "<|tool_call>call:get_weather{n:3}<tool_call|>",  # missing required city
        "<|tool_call>call:nope{}<tool_call|>",  # unknown tool
        "plain text",  # a forced call cannot start with prose
        '<|tool_call>call:get_weather{city:<|"|>x<|"|>,n:"3"}<tool_call|>',  # string where an integer belongs
    ],
)
def test_malformed_calls_are_blocked(tok, grammar, text):
    ids = tok.encode(text, add_special_tokens=False)
    assert accepted(grammar, ids) is not None


def test_named_choice_compiles_for_that_tool_only(tok):
    g = tcg.compile_tool_grammar(
        TOOLS, tok, len(tok), tool_choice={"name": "ping"}, parallel=True
    )
    assert g is not None and "get_weather" not in g.lark


def test_union_parameter_compiles(tok):
    bad = [
        {
            "type": "function",
            "function": {
                "name": "u",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "a": {"anyOf": [{"type": "string"}, {"type": "integer"}]}
                    },
                },
            },
        }
    ]
    g = tcg.compile_tool_grammar(bad, tok, len(tok), tool_choice="required")
    assert g is not None and "|" in g.lark  # both alternatives, no longer a 400
    assert np  # numpy is the mask carrier


# B-578: ordinary agent tool schemas leave a type out, allow several, or share a definition; a forced choice was refused
OPEN = {
    "type": "object",
    "properties": {
        "any": {"description": "no type"},
        "both": {"type": ["string", "integer"]},
        "free": {"type": "object"},
        "list": {"type": "array"},
        "pick": {"enum": [1, "two"]},
        "ref": {"$ref": "#/$defs/P"},
        "tree": {"$ref": "#/$defs/N"},
    },
    "$defs": {
        "P": {
            "type": "object",
            "properties": {"a": {"type": "string"}},
            "required": ["a"],
        },
        "N": {
            "type": "object",
            "properties": {"next": {"$ref": "#/$defs/N"}, "v": {"type": "integer"}},
        },
    },
}


@pytest.mark.parametrize(
    "args",
    [
        {"any": "x"},
        {"any": {"k": [1, True, "s"], "m": {}}},
        {"both": 3},
        {"both": "three"},
        {"free": {"a b": "c", "n": 1.5}},
        {"list": [["x"], 2]},
        {"pick": "two", "ref": {"a": "b"}},
        {"tree": {"next": {"next": {"v": 2}, "v": 1}}},
    ],
)
def test_a_schema_that_names_no_single_type_still_takes_a_forced_call(tok, args):
    tools = [{"type": "function", "function": {"name": "f", "parameters": OPEN}}]
    g = tcg.compile_tool_grammar(
        tools, tok, len(tok), tool_choice="required", parallel=False
    )
    assert g is not None
    text = render(tok, "f", args)
    assert accepted(g, tok.encode(text, add_special_tokens=False)) is None, text


def test_an_open_schema_still_holds_what_it_does_name(tok):
    tools = [{"type": "function", "function": {"name": "f", "parameters": OPEN}}]
    g = tcg.compile_tool_grammar(
        tools, tok, len(tok), tool_choice="required", parallel=False
    )
    wrong = render(tok, "f", {"ref": {"a": "b"}}).replace("a:", "z:")
    assert accepted(g, tok.encode(wrong, add_special_tokens=False)) is not None
