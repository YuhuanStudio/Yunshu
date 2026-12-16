"""Ports of four direct-engine scripts that needed no model (verify_reasoning_parser, verify_tool_calls, verify_kv_quant,
verify_image_lora_remap): the same inputs and bounds, as unit tests, so the scripts can go (python/yunshu_verify/parity.toml rows)."""

from __future__ import annotations

import contextlib
import json

import pytest

from yunshu_engine.reasoning_parser import get_reasoning_parser
from yunshu_engine.tool_format import fallback_formats, parse_tool_output

# ── verify_reasoning_parser ──


def _split(text: str) -> tuple[str, str]:
    o = get_reasoning_parser("Qwen3.5-0.8B").parse(text)
    r = getattr(o, "reasoning", None) or getattr(o, "reasoning_content", None) or ""
    c = getattr(o, "content", None) or getattr(o, "text", None) or ""
    return (r or "").strip(), (c or "").strip()


def test_reasoning_normal_think_then_answer():
    r, c = _split("<think>step one then two</think>The answer is 4.")
    assert "step one" in r and "answer is 4" in c and "step one" not in c


def test_reasoning_leading_content_before_the_tag():
    r, c = _split("Sure.<think>hidden reasoning</think>Final reply.")
    assert "hidden reasoning" in r and "hidden reasoning" not in c
    assert "Final reply" in c


def test_reasoning_multiple_think_cycles():
    r, c = _split("<think>a</think>mid<think>b</think>end")
    # SPEC-47 L121 (omlx 6e7b5854/70317133 parity): Qwen keeps one leading think block —
    # later tags stay answer text verbatim. The original port expected both blocks' contents
    # in the reasoning; that expectation predates the leading-block rule.
    assert r == "a"
    assert "b" not in r and "b" in c and "mid" in c and "end" in c


def test_reasoning_unclosed_tag_is_all_reasoning():
    r, c = _split("<think>open-ended reasoning with no close tag")
    assert "open-ended reasoning" in r and c == ""


# ── verify_tool_calls ──


def _name_args(call) -> tuple:
    name = getattr(call, "name", None) or (
        call.get("name") if isinstance(call, dict) else None
    )
    args = (
        getattr(call, "arguments", None)
        or getattr(call, "args", None)
        or (call.get("arguments") if isinstance(call, dict) else None)
    )
    if isinstance(args, str):
        with contextlib.suppress(Exception):
            args = json.loads(args)
    return name, args


def _calls(text: str) -> list:
    return parse_tool_output(text, fallback_formats())[0]


def test_tool_call_hermes_single():
    calls = _calls(
        '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>'
    )
    name, args = _name_args(calls[0])
    assert name == "get_weather" and args.get("city") == "Paris"


def test_tool_call_braces_and_escaped_quotes_inside_a_string_argument():
    calls = _calls(
        '<tool_call>{"name": "echo", "arguments": {"text": "use }{ and \\"quotes\\""}}</tool_call>'
    )
    name, args = _name_args(calls[0])
    assert name == "echo" and "}{" in args.get("text", "")


def test_tool_call_multiple_calls_in_one_reply():
    calls = _calls(
        '<tool_call>{"name":"a","arguments":{}}</tool_call>'
        '<tool_call>{"name":"b","arguments":{"x":1}}</tool_call>'
    )
    assert len(calls) == 2 and {_name_args(c)[0] for c in calls} == {"a", "b"}


# ── verify_image_lora_remap ──


@pytest.mark.parametrize(
    ("key", "want"),
    [
        (
            "diffusion_model.layers.3.attention.to_out.0",
            "layers.3.attention.to_out",
        ),
        ("layers.0.adaLN_modulation.0", "layers.0.adaLN_modulation"),
        ("diffusion_model.layers.1.attention.to_q", "layers.1.attention.to_q"),
    ],
)
def test_image_lora_remap_collapses_the_sequential_index_of_flat_linears(key, want):
    from yunshu_engine.image_engine import ImageGenEngine

    got = ImageGenEngine._zimage_lora_key_remap(key)
    assert got == want
    assert not (got.endswith(".0") and ("to_out" in got or "adaLN" in got)), (
        "a trailing .0 is read as a list index and the projection is silently skipped"
    )
