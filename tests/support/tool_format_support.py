"""Shared helpers of test_tool_format.py (moved to tests/support so other test modules do not import a test module)."""

from __future__ import annotations

from types import SimpleNamespace

from yunshu_engine.tool_format import (
    formats_for_tokenizer,
)


def _tok(template):
    return SimpleNamespace(chat_template=template)


# Minimal chat templates carrying each family's markers (what the registry reads).
TEMPLATES = {
    "gemma4": "{{ '<|tool_call>call:' }}{{ '<tool_call|>' }}",
    "qwen3_coder": "{{ '<tool_call>\\n<function=' }}",
    "glm47": "{{ '<tool_call>' }}{{ '<arg_key>' }}",
    "mistral": "{{ '[TOOL_CALLS]' }}",
    "pythonic": "{{ '<|tool_call_start|>' }}{{ '<|tool_call_end|>' }}",
    "deepseek": "{{ '<｜tool▁calls▁begin｜>' }}",
    # Cohere Command R7B: the upstream cohere2_moe parser is selected by this marker.
    # Phi-4-mini: <|tool_call|>[...]<|/tool_call|>
    "phi4_mini": "{{ '<|tool_call|>' }}{{ '<|/tool_call|>' }}",
    "cohere2_moe": "{{ '<|START_ACTION|>' }}{{ '<|END_ACTION|>' }}",
}


def _formats(name):
    return formats_for_tokenizer(_tok(TEMPLATES[name]))
