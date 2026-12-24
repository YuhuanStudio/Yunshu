"""B-578, the class: every native tool family compiles a forced choice for ordinary JSON Schema, not only for flat typed
parameters. Shared definitions were dropped where a parameter's schema is written alone."""

from types import SimpleNamespace

import pytest

from yunshu_engine import tool_family_grammar as tfg
from yunshu_engine.arch import formats
from yunshu_engine.tool_call_grammar import ToolSpec

llguidance = pytest.importorskip("llguidance")

SCHEMAS = {
    "untyped": {
        "type": "object",
        "properties": {"q": {"description": "x"}},
        "required": ["q"],
    },
    "array": {"type": "object", "properties": {"q": {"type": "array"}}},
    "types": {"type": "object", "properties": {"q": {"type": ["string", "integer"]}}},
    "ref": {
        "type": "object",
        "properties": {"q": {"$ref": "#/$defs/P"}},
        "$defs": {"P": {"type": "object", "properties": {"a": {"type": "string"}}}},
    },
    "recursive": {
        "type": "object",
        "properties": {"q": {"$ref": "#/definitions/N"}},
        "definitions": {
            "N": {"type": "object", "properties": {"n": {"$ref": "#/definitions/N"}}}
        },
    },
    "int_enum": {"type": "object", "properties": {"q": {"enum": [1, 2]}}},
    "true_schema": {"type": "object", "properties": {"q": True}},
}


@pytest.mark.parametrize("family", sorted(formats.table("tool_family_shapes")))
@pytest.mark.parametrize("name", sorted(SCHEMAS))
def test_every_family_compiles_the_schema(family, name):
    tok = SimpleNamespace(convert_tokens_to_ids=lambda t: None)
    fmt = SimpleNamespace(name=family, start="<S>", end="<E>", meta={})
    lark = tfg.build_native_grammar(
        [ToolSpec("f", SCHEMAS[name])], fmt, tok, only=None, parallel=True
    )
    matcher = llguidance.LLMatcher
    assert not matcher.validate_grammar(matcher.grammar_from_lark(lark))
