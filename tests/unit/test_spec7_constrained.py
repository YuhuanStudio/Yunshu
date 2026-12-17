"""SPEC-7 C4: a schema keyword is enforced or rejected, never silently ignored (both engines).

Random walks over the allowed tokens must finish as valid JSON for every supported keyword;
a keyword neither engine can enforce is an UnsupportedSchemaError at build time."""

from __future__ import annotations

import json
import random

import pytest

jsonschema = pytest.importorskip("jsonschema")
pytest.importorskip("llguidance")
pytest.importorskip("transformers")
pytest.importorskip("gguf")

from tests.support.cpu_models import (  # noqa: E402
    build_tokenizer,
    fetch_qwen_vocab,
    qwen_vocab_gguf,
    session_dir,
)
from yunshu_engine import settings  # noqa: E402
from yunshu_engine.grammar_constraint import build_json_constraint  # noqa: E402
from yunshu_engine.json_schema import UnsupportedSchemaError  # noqa: E402

_orig = settings.get


def O(**p):  # noqa: E743 - a schema builder
    return {"type": "object", "properties": p, "required": list(p)}


ENFORCED = {
    "pattern": O(a={"type": "string", "pattern": "^[a-c]{2,4}$"}),
    "length": O(a={"type": "string", "minLength": 3, "maxLength": 5}),
    "range": O(a={"type": "integer", "minimum": 10, "maximum": 20}),
    "exclusive": O(a={"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1}),
    "multipleOf": O(a={"type": "integer", "multipleOf": 5}),
    "items": O(
        a={
            "type": "array",
            "items": {"type": "string", "maxLength": 3},
            "minItems": 2,
            "maxItems": 2,
        }
    ),
    "const_enum": O(a={"const": "x"}, b={"enum": [1, "two", None]}),
    "oneOf": O(a={"oneOf": [{"type": "integer"}, {"type": "string", "maxLength": 2}]}),
    "additional": {
        "type": "object",
        "properties": {"a": {"type": "integer", "maximum": 9}},
        "additionalProperties": False,
    },
    "patternProperties": {
        "type": "object",
        "patternProperties": {"^x_[a-c]{1,2}$": {"type": "integer", "maximum": 9}},
        "additionalProperties": False,
    },
    "prefixItems": {
        "type": "array",
        "prefixItems": [{"type": "integer"}, {"type": "string"}],
        "items": False,
        "minItems": 2,
    },
    "ref": {
        "$defs": {"p": {"type": "integer", "minimum": 1, "maximum": 9}},
        "type": "object",
        "properties": {"a": {"$ref": "#/$defs/p"}},
        "required": ["a"],
    },
}
# keywords the engines cannot enforce: rejected up front
REJECTED = {
    "uniqueItems": O(
        a={"type": "array", "items": {"type": "integer"}, "uniqueItems": True}
    ),
    "if_then": {
        "type": "object",
        "properties": {"k": {"type": "string"}},
        "if": {"properties": {"k": {"const": "a"}}},
        "then": {"required": ["k"]},
    },
    "dependentRequired": {
        "type": "object",
        "properties": {"a": {"type": "integer"}},
        "dependentRequired": {"a": ["b"]},
    },
    "not": O(a={"type": "string", "not": {"enum": ["bad"]}}),
}


@pytest.fixture(scope="module")
def tok():
    """The real Qwen tokenizer built from the CPU vocab fixture (tests.support.cpu_models), so
    this file also runs inside the ci-local sandbox, where the on-disk checkpoints are unreadable
    and it used to skip every test. Fetches the 5.9 MB vocab GGUF once when absent (the sandbox
    allows network); skips only when it cannot be had — fail closed, as before."""
    if qwen_vocab_gguf() is None:
        try:
            fetch_qwen_vocab()
        except Exception:  # noqa: BLE001
            pytest.skip("Qwen vocab GGUF absent and fetch failed")
    return build_tokenizer(session_dir("spec7-constrained"))


def _engine(monkeypatch, engine):
    monkeypatch.setattr(
        settings,
        "get",
        lambda name, *a, **k: (
            engine if name == "YUNSHU_JSON_SCHEMA_ENGINE" else _orig(name, *a, **k)
        ),
    )


def _walk(tok, schema, seed):
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    rng = random.Random(seed)
    c = build_json_constraint(schema, tok)
    out: list[int] = []
    for step in range(250):
        allowed = list(c.get_allowed_tokens(tok, out))
        assert allowed, f"dead end after {tok.decode(out)!r}"
        stop = [t for t in allowed if t in eos]
        if stop and (len(stop) == len(allowed) or rng.random() < 0.4 or step > 150):
            return tok.decode(out)
        pick = rng.choice([t for t in allowed if t not in eos])
        out.append(pick)
        c.advance(tok.decode([pick]))
    return None


@pytest.mark.parametrize("engine", ["llguidance", "inhouse"])
@pytest.mark.parametrize("name", list(ENFORCED))
def test_supported_keyword_is_enforced(tok, monkeypatch, engine, name):
    _engine(monkeypatch, engine)
    schema = ENFORCED[name]
    done = 0
    for seed in range(4):
        text = _walk(tok, schema, seed)
        if text is None:
            continue
        done += 1
        jsonschema.Draft202012Validator(schema).validate(json.loads(text))
    assert done >= 1


@pytest.mark.parametrize("engine", ["llguidance", "inhouse"])
@pytest.mark.parametrize("name", list(REJECTED))
def test_unenforceable_keyword_is_rejected_not_ignored(tok, monkeypatch, engine, name):
    _engine(monkeypatch, engine)
    with pytest.raises(UnsupportedSchemaError):
        build_json_constraint(REJECTED[name], tok)
