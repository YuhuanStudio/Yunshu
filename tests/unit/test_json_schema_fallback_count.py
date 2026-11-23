"""R-8d: a JSON schema llguidance cannot take, served by the in-house engine, is counted (never silent)."""

import pytest

from yunshu_engine import fallbacks, grammar_constraint
from yunshu_engine.json_schema import JsonSchemaConstraint, UnsupportedSchemaError


def _unsupported(_schema):
    raise UnsupportedSchemaError("llg cannot compile this")


def test_inhouse_fallback_is_counted(monkeypatch):
    fallbacks.reset()
    monkeypatch.setattr(grammar_constraint, "validate_llg_json_schema", _unsupported)
    schema = {"type": "object", "properties": {"a": {"type": "integer"}}}
    built = grammar_constraint.build_json_constraint(schema, tokenizer=object())
    assert isinstance(built, JsonSchemaConstraint)
    assert fallbacks.counts()["json_schema_inhouse"]["count"] == 1
    grammar_constraint.build_json_constraint(schema, tokenizer=object())
    assert fallbacks.counts()["json_schema_inhouse"]["count"] == 2


def test_neither_engine_still_raises_and_a_supported_schema_counts_nothing(monkeypatch):
    fallbacks.reset()
    monkeypatch.setattr(grammar_constraint, "validate_llg_json_schema", lambda s: None)
    monkeypatch.setattr(
        grammar_constraint, "LlgJsonSchemaConstraint", lambda *a, **k: object()
    )
    grammar_constraint.build_json_constraint({"type": "object"}, tokenizer=object())
    assert "json_schema_inhouse" not in fallbacks.counts()
    monkeypatch.setattr(grammar_constraint, "validate_llg_json_schema", _unsupported)
    with pytest.raises(UnsupportedSchemaError):
        grammar_constraint.build_json_constraint(
            {"type": "string", "pattern": "("}, tokenizer=object()
        )
