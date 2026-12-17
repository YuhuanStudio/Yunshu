"""Tools and a response format in one request: the engine's `tool_calls | schema_reply` grammar (SPEC-11).

Uses the CPU tokenizer fixture (tests.support.cpu_models - the real Qwen vocabulary from
llama.cpp's vocab-only GGUF), so this file also runs inside the ci-local sandbox, where the
on-disk checkpoints are unreadable and it used to skip every test. Each style gets the
tokenizer of its real checkpoint family built from that vocabulary: the Qwen2.5-Instruct
template teaches JSON calls between the tool-call markers, the Qwen3.5/Qwen3.8 template
teaches XML function-call markup; the real checkpoints bundle the markers as additional
special tokens and the grammar needs them as single tokens, so the fixture adds the same.
Fetches the 5.9 MB vocab GGUF once when absent; skips only when it cannot be had - fail
closed, as before.
"""

from __future__ import annotations

import json

import pytest

pytest.importorskip("llguidance")
pytest.importorskip("transformers")
pytest.importorskip("gguf")

from tests.support.cpu_models import (  # noqa: E402
    build_tokenizer,
    fetch_qwen_vocab,
    qwen_vocab_gguf,
    session_dir,
)
from tests.support.wire_harness import ScriptedEngine  # noqa: E402
from yunshu_engine import tool_call_grammar as tcg  # noqa: E402
from yunshu_engine import tool_schema_union as union  # noqa: E402

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]
SCHEMA = {
    "type": "object",
    "properties": {"a": {"type": "string"}},
    "required": ["a"],
    "additionalProperties": False,
}


# The markers the real checkpoints bundle as additional special tokens; the tool grammar
# keys on the call markers being single tokens. The Qwen3.x family also bundles the
# reasoning pair.
_CALL_MARKERS = ["<tool_call>", "</tool_call>"]
_THINK_MARKERS = ["<think>", "</think>"]


@pytest.fixture(scope="module", params=["json", "xml"])
def style(request):
    return request.param


@pytest.fixture(scope="module")
def tok(style):
    if qwen_vocab_gguf() is None:
        try:
            fetch_qwen_vocab()
        except Exception:  # noqa: BLE001
            pytest.skip("Qwen vocab GGUF absent and fetch failed")
    built = build_tokenizer(
        session_dir(f"tool-schema-union-{style}"),
        template="qwen25" if style == "json" else "qwen38",
    )
    markers = _CALL_MARKERS + (_THINK_MARKERS if style == "xml" else [])
    built.add_special_tokens({"additional_special_tokens": markers})
    return built


@pytest.fixture
def engine(tok):
    eng = ScriptedEngine()
    eng._tokenizer = tok
    eng._config = {"vocab_size": len(tok) + 100}
    eng._get_eos_ids = lambda: [tok.eos_token_id]
    return eng


CALLS = {
    "json": '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>',
    "xml": "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>",
}


def accepts(tok, lark: str, text: str) -> bool:
    """Whether the grammar takes ``text`` token by token and may stop after it."""
    from llguidance import LLMatcher

    llt = tcg.llg_tokenizer(tok, len(tok) + 100)
    m = LLMatcher(llt, LLMatcher.grammar_from_lark(lark))
    assert not m.get_error()
    for t in tok.encode(text, add_special_tokens=False):
        if not m.consume_token(t):
            return False
    return m.is_accepting() or m.is_stopped()


def test_union_takes_a_tool_call_or_a_schema_reply(engine, tok, style):
    spec = union.union_spec(engine, TOOLS, SCHEMA, True)
    assert spec["type"] == "cfg"
    lark = spec["grammar"]
    assert lark.count("start:") == 1 and "start: tool_calls | schema_reply" in lark
    assert accepts(tok, lark, CALLS[style])
    assert accepts(tok, lark, '{"a": "hello"}')


def test_union_refuses_what_is_neither_branch(engine, tok, style):
    lark = union.union_spec(engine, TOOLS, SCHEMA, True)["grammar"]
    assert not accepts(tok, lark, "Sure, I can help")  # prose is neither
    assert not accepts(tok, lark, '{"b": 1}')  # the schema's reply, violated
    assert not accepts(tok, lark, CALLS[style].replace("get_weather", "other"))
    assert not accepts(tok, lark, 'Here: {"a": "x"}')  # no text before the JSON


def test_union_is_cached_per_request_shape(engine):
    one = union.union_spec(engine, TOOLS, SCHEMA, True)
    assert union.union_spec(engine, TOOLS, SCHEMA, True) is one
    assert union.union_spec(engine, TOOLS, {"type": "object"}, True) is not one


def test_json_object_format_joins_too(engine, tok, style):
    lark = union.union_spec(engine, TOOLS, "json_object", True)["grammar"]
    assert accepts(tok, lark, '{"anything": 1}')
    assert accepts(tok, lark, CALLS[style])


def test_choice_modes_in_the_engine(engine):
    """none keeps the schema; forced makes the reply the call and drops the format; auto joins them."""

    def run(choice):
        kwargs = {
            "tools": TOOLS,
            "tool_choice": choice,
            "json_schema": dict(SCHEMA),
        }
        engine._request_template_extra(kwargs)
        return kwargs

    assert run("none")["json_schema"] == SCHEMA
    forced = run("required")
    assert forced["json_schema"] is None and forced["_tool_spec"]["tool_choice"]
    named = run({"type": "function", "function": {"name": "get_weather"}})
    assert named["json_schema"] is None and named["_tool_spec"]["tool_choice"] == {
        "name": "get_weather"
    }
    auto = run("auto")
    assert auto["json_schema"]["type"] == "cfg" and "_tool_spec" not in auto
    assert run(None)["json_schema"]["type"] == "cfg"


def test_unsupported_formats_say_why(monkeypatch):
    assert union.unsupported_reason(SCHEMA) is None
    assert "regex" in union.unsupported_reason({"type": "regex", "pattern": "a+"})
    from yunshu_engine import settings

    real = settings.get
    monkeypatch.setattr(
        settings,
        "get",
        lambda k, *a: "inhouse" if k == "YUNSHU_JSON_SCHEMA_ENGINE" else real(k, *a),
    )
    assert "in-house" in union.unsupported_reason(SCHEMA)


def test_the_union_text_is_valid_json_round_trip(engine, style):
    lark = union.union_spec(engine, TOOLS, SCHEMA, False)["grammar"]
    assert json.dumps(SCHEMA["properties"]["a"]) in lark
