"""Golden of the parsed request: each protocol's request model, validated, dumped (unset fields dropped).

Pins what every request parser accepts and normalises (null means unset, stop str -> list, effort folding, field
aliases) before the canonical request replaces the four hand-written models. Regenerate only on an intended change:
YUNSHU_REGEN_STREAM_GOLDEN=1.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from yunshu_gateway.wire.parsers.anthropic import AnthropicMessagesRequest
from yunshu_gateway.wire.parsers.completions import CompletionRequest
from yunshu_gateway.wire.parsers.openai_chat import ChatCompletionRequest
from yunshu_gateway.wire.parsers.responses import ResponsesRequest

GOLDEN = Path(__file__).parent.parent / "fixtures" / "request_parse_golden.json"
FN = {
    "name": "f",
    "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}},
}
SCHEMA = {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]}
MSGS = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]

SAMPLES: dict[str, dict[str, dict]] = {
    "chat": {
        "minimal": {"model": "m", "messages": MSGS},
        "sampling": {
            "model": "m",
            "messages": MSGS,
            "temperature": 0.2,
            "top_p": 0.9,
            "top_k": 40,
            "seed": 7,
            "max_completion_tokens": 50,
            "max_tokens": 9,
            "frequency_penalty": 0.1,
        },
        "nulls": {
            "model": "m",
            "messages": MSGS,
            "temperature": None,
            "stop": None,
            "tools": None,
            "max_tokens": None,
        },
        "stop_str": {"model": "m", "messages": MSGS, "stop": "END"},
        "tools": {
            "model": "m",
            "messages": MSGS,
            "tools": [{"type": "function", "function": FN}],
            "tool_choice": {"type": "function", "function": {"name": "f"}},
            "parallel_tool_calls": False,
        },
        "schema": {
            "model": "m",
            "messages": MSGS,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "n", "schema": SCHEMA},
            },
        },
        "effort": {"model": "m", "messages": MSGS, "reasoning_effort": "high"},
        "template_kwargs": {
            "model": "m",
            "messages": MSGS,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        "stream_usage": {
            "model": "m",
            "messages": MSGS,
            "stream": True,
            "stream_options": {"include_usage": True},
            "logprobs": True,
            "top_logprobs": 3,
        },
    },
    "completions": {
        "minimal": {"model": "m", "prompt": "q"},
        "sampling": {
            "model": "m",
            "prompt": "q",
            "max_tokens": 5,
            "temperature": 0,
            "n": 2,
            "echo": True,
            "logprobs": 2,
            "stop": ["a", "b"],
        },
        "nulls": {"model": "m", "prompt": "q", "stop": None, "max_tokens": None},
        "token_prompt": {"model": "m", "prompt": [1, 2, 3]},
    },
    "responses": {
        "minimal": {"model": "m", "input": "q"},
        "sampling": {
            "model": "m",
            "input": "q",
            "temperature": 0.3,
            "top_p": 0.8,
            "max_output_tokens": 40,
            "seed": 3,
        },
        "nulls": {"model": "m", "input": "q", "temperature": None, "tools": None},
        "tools": {
            "model": "m",
            "input": "q",
            "tools": [{"type": "function", **FN}],
            "tool_choice": "required",
            "parallel_tool_calls": False,
        },
        "text_format": {
            "model": "m",
            "input": "q",
            "text": {"format": {"type": "json_schema", "name": "n", "schema": SCHEMA}},
        },
        "reasoning": {"model": "m", "input": "q", "reasoning": {"effort": "low"}},
        "items": {
            "model": "m",
            "input": [
                {"role": "user", "content": [{"type": "input_text", "text": "q"}]}
            ],
            "instructions": "be brief",
        },
    },
    "anthropic": {
        "minimal": {
            "model": "m",
            "max_tokens": 10,
            "messages": [{"role": "user", "content": "q"}],
        },
        "sampling": {
            "model": "m",
            "max_tokens": 10,
            "messages": [{"role": "user", "content": "q"}],
            "temperature": 0.5,
            "top_k": 20,
            "stop_sequences": ["x"],
            "system": "s",
        },
        "nulls": {
            "model": "m",
            "max_tokens": 10,
            "messages": [{"role": "user", "content": "q"}],
            "temperature": None,
            "tools": None,
        },
        "tools": {
            "model": "m",
            "max_tokens": 10,
            "messages": [{"role": "user", "content": "q"}],
            "tools": [
                {"name": "f", "description": "d", "input_schema": {"type": "object"}}
            ],
            "tool_choice": {"type": "tool", "name": "f"},
        },
        "thinking": {
            "model": "m",
            "max_tokens": 4000,
            "messages": [{"role": "user", "content": "q"}],
            "thinking": {"type": "enabled", "budget_tokens": 1024},
        },
        "effort": {
            "model": "m",
            "max_tokens": 10,
            "messages": [{"role": "user", "content": "q"}],
            "output_config": {"effort": "high"},
        },
    },
}


def _model_class(proto: str):

    return {
        "chat": ChatCompletionRequest,
        "completions": CompletionRequest,
        "responses": ResponsesRequest,
        "anthropic": AnthropicMessagesRequest,
    }[proto]


def _dump(proto: str, body: dict):
    try:
        req = _model_class(proto)(**body)
    except Exception as exc:  # the rejection is part of the contract
        return {"rejected": type(exc).__name__}
    return json.loads(
        json.dumps(
            req.model_dump(exclude_none=True, exclude_unset=False),
            default=str,
            sort_keys=True,
        )
    )


CELLS = [(p, n) for p, names in SAMPLES.items() for n in names]


@pytest.mark.parametrize(("proto", "name"), CELLS)
def test_parsed_request_equals_golden(proto, name):
    got = _dump(proto, SAMPLES[proto][name])
    key = f"{proto}/{name}"
    data = json.loads(GOLDEN.read_text()) if GOLDEN.exists() else {}
    if os.environ.get("YUNSHU_REGEN_STREAM_GOLDEN"):
        data[key] = got
        GOLDEN.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
        return
    assert got == data[key]
