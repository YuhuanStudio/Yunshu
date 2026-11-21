"""Gemma's native tool grammar takes anyOf / oneOf (the Responses computer tool's actions array)."""

from types import SimpleNamespace

from yunshu_engine import tool_family_grammar as tfg
from yunshu_engine.tool_call_grammar import ToolSpec

SCHEMA = {
    "type": "object",
    "properties": {
        "actions": {
            "type": "array",
            "items": {
                "anyOf": [
                    {
                        "type": "object",
                        "properties": {"type": {"enum": ["screenshot"]}},
                        "required": ["type"],
                    },
                    {
                        "type": "object",
                        "properties": {
                            "type": {"enum": ["click"]},
                            "x": {"type": "integer"},
                        },
                        "required": ["type", "x"],
                    },
                ]
            },
        }
    },
    "required": ["actions"],
}


def test_union_items_compile_to_alternatives():
    tok = SimpleNamespace(convert_tokens_to_ids=lambda t: 7 if "|" in t else None)
    fmt = SimpleNamespace(name="gemma4", start="<|tool_call>", end="<tool_call|>")
    grammar = tfg.build_native_grammar(
        [ToolSpec("computer", SCHEMA)], fmt, tok, only=None, parallel=True
    )
    assert "screenshot" in grammar and "click" in grammar and " | " in grammar
