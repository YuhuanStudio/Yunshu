"""The wire dialect helpers that take an engine annotate it with the gateway protocol, not nothing."""

from __future__ import annotations

import inspect

import pytest

from yunshu_gateway.wire import anthropic_dialect, chat_dialect, responses_dialect

CASES = [
    (chat_dialect, "vlm_tool_plan"),
    (chat_dialect, "vlm_renders_tools"),
    (anthropic_dialect, "apply_native_tools"),
    (anthropic_dialect, "canonical"),
    (anthropic_dialect, "check_prefill"),
    (responses_dialect, "fit_prompt"),
    (responses_dialect, "plan_tools"),
    (responses_dialect, "tool_streamer_for"),
    (responses_dialect, "resolve_tool_calls"),
]


@pytest.mark.parametrize(("module", "name"), CASES)
def test_engine_parameter_is_annotated(module, name):
    param = inspect.signature(getattr(module, name)).parameters["engine"]
    assert param.annotation == "GatewayEngine"
