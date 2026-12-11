"""Lazy constraints preserve reasoning and constrain every triggered structure."""

import json

import pytest
from llguidance import LLMatcher, LLTokenizer, TokenizerWrapper

from tests.support.async_events import agen, drain
from tests.support.model_paths import model_dir
from tests.support.structural_tag_support import ByteTokenizer  # noqa: F401,F811
from yunshu_gateway.schemas.structured_outputs import (
    fold_structured_outputs,
    structural_tag_grammar,
)

SPEC = {
    "type": "structural_tag",
    "structures": [
        {
            "begin": "<tool=weather>",
            "end": "</tool>",
            "schema": {
                "type": "object",
                "properties": {"city": {"const": "Taipei"}},
                "required": ["city"],
                "additionalProperties": False,
            },
        }
    ],
    "triggers": ["<tool="],
}


def matcher():
    lark = structural_tag_grammar(SPEC)
    return LLMatcher(
        LLTokenizer(TokenizerWrapper(ByteTokenizer())),
        LLMatcher.grammar_from_lark(lark),
    )


@pytest.mark.parametrize(
    "text",
    [
        "<think>任意推理 {broken json}</think> plain prose",
        'reasoning <tool=weather>{"city":"Taipei"}</tool> more prose',
        '<tool=weather>{"city":"Taipei"}</tool><tool=weather>{"city":"Taipei"}</tool>',
    ],
)
def test_reasoning_free_and_repeated_tags(text):
    m = matcher()
    for byte in text.encode():
        assert m.consume_token(byte), m.get_error()
    assert m.is_accepting()


@pytest.mark.parametrize(
    "text",
    [
        "<tool=wrong>{}",
        '<tool=weather>{"city":"Tokyo"}',
        '<tool=weather>{"unexpected":1}',
        "<tool=weather>not json",
    ],
)
def test_trigger_constrains_and_blocks_early_eos(text):
    m = matcher()
    prefix = "<think>free</think><tool=weather>"
    for byte in prefix.encode():
        assert m.consume_token(byte)
    assert not m.is_accepting()
    m = matcher()
    assert not all(m.consume_token(byte) for byte in text.encode())


def test_api_folds_to_cfg_on_both_serving_paths():
    from yunshu_gateway.routers._chat_shared import parse_response_format_or_400
    from yunshu_gateway.wire.parsers.completions import CompletionRequest
    from yunshu_gateway.wire.parsers.openai_chat import ChatCompletionRequest

    for cls in (ChatCompletionRequest, CompletionRequest):
        kwargs = (
            {"model": "test", "messages": [{"role": "user", "content": "hi"}]}
            if cls is ChatCompletionRequest
            else {"model": "test", "prompt": "hi"}
        )
        req = cls(**kwargs, response_format=SPEC)
        spec = parse_response_format_or_400(req.response_format, None)
        assert spec["type"] == "cfg"
    folded = fold_structured_outputs(
        {"structured_outputs": {"structural_tag": json.dumps(SPEC)}}
    )
    assert folded["response_format"] == SPEC


@pytest.mark.parametrize(
    "update",
    [
        {"triggers": []},
        {"structures": []},
        {"triggers": ["bad"]},
        {"triggers": ["<tool=", "<tool=weather>"]},
    ],
)
def test_invalid_spec_rejected(update):
    with pytest.raises(ValueError):
        structural_tag_grammar({**SPEC, **update})


def test_actual_qwen_reasoning_special_tokens_remain_free():
    from transformers import AutoTokenizer

    from yunshu_engine.grammar_constraint import CfgGrammarConstraint

    path = model_dir("Qwen3.5-0.8B-MLX-bf16")
    if not path.exists():
        pytest.skip("local Qwen tokenizer unavailable")
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    c = CfgGrammarConstraint(structural_tag_grammar(SPEC), tokenizer=tok)
    text = '<think>自由推理</think><tool=weather>{"city":"Taipei"}</tool>'
    for tid in tok.encode(text, add_special_tokens=False):
        c.advance_token(tid)
        assert not c._dead, c._matcher.get_error()
    assert c._matcher.is_accepting()


def test_special_trigger_and_schema_marker_const():
    from transformers import AutoTokenizer

    from yunshu_engine.grammar_constraint import CfgGrammarConstraint

    path = model_dir("Qwen3.5-0.8B-MLX-bf16")
    if not path.exists():
        pytest.skip("local Qwen tokenizer unavailable")
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    spec = {
        "structures": [
            {
                "begin": "<tool_call>",
                "end": "</tool_call>",
                "schema": {"const": "<think>"},
            }
        ],
        "triggers": ["<tool_call>"],
    }
    c = CfgGrammarConstraint(structural_tag_grammar(spec), tokenizer=tok)
    ids = tok.encode("free </think><tool_call>", add_special_tokens=False)
    for piece in ['"', "<", "think", ">", '"']:
        ids += tok.encode(piece, add_special_tokens=False)
    ids += tok.encode("</tool_call>", add_special_tokens=False)
    for tid in ids:
        c.advance_token(tid)
        assert not c._dead, c._matcher.get_error()
    assert c._matcher.is_accepting()


def test_responses_structural_tag_maps_to_same_cfg():
    from yunshu_gateway.wire.parsers.responses import ResponsesRequest
    from yunshu_gateway.wire.request import (
        parse_response_format_unchecked as _parse_response_format_unchecked,
    )

    req = ResponsesRequest(model="test", input="hi", response_format=SPEC)
    assert _parse_response_format_unchecked(req.response_format)["type"] == "cfg"


def test_empty_arguments_stream_is_valid_json_on_actual_chat_route(monkeypatch):
    from tests.support.wire_harness import Script, install

    http, _ = install(
        monkeypatch,
        Script(pieces=['<tool_call>{"name":"ping","arguments":{}}</tool_call>']),
    )
    reply = http.post(
        "/v1/chat/completions",
        json={
            "model": "scripted",
            "messages": [{"role": "user", "content": "ping"}],
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "ping", "parameters": {"type": "object"}},
                }
            ],
            "stream": True,
        },
    )
    assert reply.status_code == 200
    fragments = []
    for line in reply.text.splitlines():
        if line.startswith("data: ") and line != "data: [DONE]":
            row = json.loads(line[6:])
            for choice in row.get("choices", []):
                for call in choice.get("delta", {}).get("tool_calls", []):
                    fragments.append(call.get("function", {}).get("arguments", ""))
    assert json.loads("".join(fragments)) == {}


def test_token_id_rollback_does_not_reuse_other_branch_mask(monkeypatch):
    from types import SimpleNamespace

    from yunshu_engine import tool_call_grammar as tcg
    from yunshu_engine.grammar_constraint import CfgGrammarConstraint

    llt = LLTokenizer(TokenizerWrapper(ByteTokenizer()))
    monkeypatch.setattr(tcg, "llg_tokenizer", lambda *_: llt)
    hf = SimpleNamespace(vocab_size=257, eos_token_id=256)
    c = CfgGrammarConstraint('start: "ab" | "xy"', tokenizer=hf)
    cp = c.checkpoint()
    c.advance_token(ord("a"))
    assert c.get_allowed_tokens(hf, []) == [ord("b")]
    c.rollback(cp)
    c.advance_token(ord("x"))
    assert c.get_allowed_tokens(hf, []) == [ord("y")]


def test_vlm_auto_tools_can_use_lazy_tags_but_forced_contract_is_preserved():
    from yunshu_gateway.routers._chat_shared import parse_response_format_or_400
    from yunshu_gateway.wire.chat_dialect import tool_schema_conflict
    from yunshu_gateway.wire.parsers.openai_chat import ChatCompletionRequest

    tools = [
        {
            "type": "function",
            "function": {"name": "weather", "parameters": {"type": "object"}},
        }
    ]
    req = ChatCompletionRequest(
        model="test",
        messages=[{"role": "user", "content": "hi"}],
        tools=tools,
        response_format=SPEC,
        tool_choice="auto",
    )
    parsed = parse_response_format_or_400(req.response_format, None)
    assert not tool_schema_conflict(req, parsed)
    forced = req.model_copy(update={"tool_choice": "required"})
    assert tool_schema_conflict(forced, parsed)
    assert not tool_schema_conflict(req, {"type": "object"})  # SPEC-11: the union
    assert tool_schema_conflict(req, {"type": "regex", "pattern": "x+"})


def test_lazy_defaults_and_native_auto_guide_do_not_conflict(monkeypatch):
    from yunshu_engine.engine import Engine
    from yunshu_engine.structural_tag import constrains_initial_output

    spec = {"type": "cfg", "grammar": structural_tag_grammar(SPEC)}
    engine = Engine.__new__(Engine)
    engine._config = {"model_type": "qwen3_5"}
    engine._model_path = "qwen"
    assert (
        engine._default_enable_thinking(
            None, constrained=constrains_initial_output(spec)
        )
        is None
    )
    assert (
        engine._default_enable_thinking(
            None, constrained=constrains_initial_output({"type": "object"})
        )
        is False
    )
    tools = [{"name": "weather", "parameters": {"type": "object"}}]
    kwargs = {"tools": tools, "tool_choice": "auto", "json_schema": spec}
    assert engine._request_template_extra(kwargs)["tools"] == tools
    assert "_tool_spec" not in kwargs
    kwargs = {"tools": tools, "tool_choice": "auto"}
    engine._request_template_extra(kwargs)
    assert "_tool_spec" not in kwargs  # auto stays unconstrained
    kwargs = {"tools": tools, "tool_choice": "required"}
    engine._request_template_extra(kwargs)
    assert "_tool_spec" in kwargs
    with pytest.raises(ValueError, match="forced tool_choice"):
        engine._request_template_extra(
            {"tools": tools, "tool_choice": "required", "json_schema": spec}
        )


@pytest.mark.parametrize("endpoint", ["chat", "responses"])
def test_lazy_forced_tool_contract_rejected_before_generation(endpoint):
    from yunshu_gateway.wire.parsers.openai_chat import ChatCompletionRequest
    from yunshu_gateway.wire.parsers.responses import ResponsesRequest

    if endpoint == "chat":
        cls = ChatCompletionRequest
        body = {
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "weather", "parameters": {"type": "object"}},
                }
            ],
        }
    else:
        cls = ResponsesRequest
        body = {
            "model": "test",
            "input": "hi",
            "tools": [
                {
                    "type": "function",
                    "name": "weather",
                    "parameters": {"type": "object"},
                }
            ],
        }
    with pytest.raises(ValueError, match="forced tool_choice"):
        cls(**body, response_format=SPEC, tool_choice="required")


@pytest.mark.parametrize("lazy", [False, True])
def test_vlm_runner_preserves_thinking_budget_only_for_lazy_tags(lazy):
    from types import SimpleNamespace

    import numpy as np

    from yunshu_engine.engine import Engine

    eng = Engine.__new__(Engine)
    eng._config = {"vocab_size": 257}
    eng._tokenizer = SimpleNamespace(
        detokenizer=SimpleNamespace(
            reset=lambda: None, finalize=lambda: None, last_segment=""
        )
    )
    eng._reasoning_markers = lambda: (1, 2, "<think>", "</think>", False)
    eng._get_eos_ids = lambda: [256]
    eng._tool_guide = lambda *_: None
    eng._build_text_constraint = lambda _: SimpleNamespace(rollback=lambda: None)
    calls = []

    @agen
    def iterate(*args, **kwargs):
        calls.append(kwargs)
        return iter([])

    eng._batch_runner = SimpleNamespace(aiter_tokens=iterate)
    schema = (
        {"type": "cfg", "grammar": structural_tag_grammar(SPEC)}
        if lazy
        else {"type": "object"}
    )
    drain(
        eng._runner_events_impl(
            np.array([1]),
            max_tokens=16,
            temperature=0,
            top_p=1,
            top_k=0,
            min_p=0,
            seed=0,
            stop=None,
            stop_token_ids=None,
            repetition_penalty=1,
            frequency_penalty=0,
            presence_penalty=0,
            logit_bias=None,
            json_schema=schema,
            enable_thinking=True,
            thinking_budget=96,
            cancel_event=None,
            stats=SimpleNamespace(finish_reason="stop"),
        )
    )
    assert calls[0]["thinking_budget"] == (96 if lazy else None)


def test_partial_trigger_matches_special_and_byte_spellings():
    from transformers import AutoTokenizer

    from yunshu_engine.grammar_constraint import CfgGrammarConstraint

    path = model_dir("Qwen3.5-0.8B-MLX-bf16")
    if not path.exists():
        pytest.skip("local Qwen tokenizer unavailable")
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    spec = {
        "structures": [
            {
                "begin": "<tool_call>",
                "end": "</tool_call>",
                "schema": {"const": {"city": "Taipei"}},
            }
        ],
        "triggers": ["<tool"],
    }
    source = structural_tag_grammar(spec)
    for special in [True, False]:
        c = CfgGrammarConstraint(source, tokenizer=tok)
        text = '<tool_call>{"city":"Taipei"}</tool_call>'
        ids = (
            tok.encode(text, add_special_tokens=False)
            if special
            else [i for ch in text for i in tok.encode(ch, add_special_tokens=False)]
        )
        for tid in ids:
            c.advance_token(tid)
            assert not c._dead, c._matcher.get_error()
        assert c._matcher.is_accepting()
    c = CfgGrammarConstraint(source, tokenizer=tok)
    for tid in tok.encode('<tool_call>{"city":"Tokyo"}', add_special_tokens=False):
        c.advance_token(tid)
    assert c._dead
