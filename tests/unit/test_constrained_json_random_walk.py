"""Whatever a constrained sampler picks from the mask, the finished text is valid JSON for the schema
(L-132: intermittent invalid constrained JSON). Random walks over the allowed tokens, both engines."""

from __future__ import annotations

import json
import random

import pytest

jsonschema = pytest.importorskip("jsonschema")
pytest.importorskip("llguidance")

from tests.support.model_paths import model_dir  # noqa: E402
from yunshu_engine import settings  # noqa: E402
from yunshu_engine.grammar_constraint import build_json_constraint  # noqa: E402

TOKENIZER = model_dir("Qwen3.5-0.8B-MLX-bf16")
SCHEMAS = [
    {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer", "minimum": 0, "maximum": 150},
            "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
        },
        "required": ["name", "age"],
        "additionalProperties": False,
    },
    {
        "type": "object",
        "properties": {
            "city": {"type": "string", "enum": ["Paris", "Tokyo"]},
            "temp": {"type": "number"},
            "ok": {"type": "boolean"},
        },
        "required": ["city", "temp", "ok"],
    },
    {
        "type": "array",
        "items": {
            "type": "object",
            "properties": {
                "id": {"type": "integer"},
                "v": {"type": ["string", "null"]},
            },
            "required": ["id"],
        },
        "minItems": 1,
        "maxItems": 3,
    },
    {
        "type": "object",
        "properties": {
            "a": {"anyOf": [{"type": "integer"}, {"type": "string", "maxLength": 4}]},
            "b": {
                "type": "object",
                "properties": {"c": {"type": "number", "minimum": -1, "maximum": 1}},
                "required": ["c"],
            },
        },
        "required": ["a", "b"],
    },
]
STEPS = 200


@pytest.fixture(scope="module")
def tok():
    if not TOKENIZER.exists():
        pytest.skip("Qwen3.5 tokenizer not available")
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(TOKENIZER))


def _walk(tok, schema, seed):
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    rng = random.Random(seed)
    c = build_json_constraint(schema, tok)
    out: list[int] = []
    for step in range(STEPS):
        allowed = list(c.get_allowed_tokens(tok, out))
        assert allowed, f"dead end after {tok.decode(out)!r}"
        stop = [t for t in allowed if t in eos]
        if stop and (len(stop) == len(allowed) or rng.random() < 0.4 or step > 120):
            return tok.decode(out)
        pick = rng.choice([t for t in allowed if t not in eos])
        out.append(pick)
        c.advance(tok.decode([pick]))
    return None  # still running at the step cap: nothing to check


@pytest.mark.parametrize("engine", ["llguidance", "inhouse"])
def test_every_finished_walk_is_valid_json(tok, monkeypatch, engine):
    monkeypatch.setattr(
        settings,
        "get",
        lambda name, *a, **k: (
            engine if name == "YUNSHU_JSON_SCHEMA_ENGINE" else _orig(name, *a, **k)
        ),
    )
    finished = 0
    for si, schema in enumerate(SCHEMAS):
        for seed in range(3):
            text = _walk(tok, schema, seed * 100 + si)
            if text is None:
                continue
            finished += 1
            jsonschema.Draft202012Validator(schema).validate(json.loads(text))
    assert finished >= 5  # the walks do finish, so the check above ran


_orig = settings.get
