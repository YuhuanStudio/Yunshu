"""_prepare_message validates the prompt against the context window once per request."""

import inspect

from yunshu_gateway.routers import anthropic as anthropic_router


def test_prefill_validation_is_not_duplicated_inline():
    src = inspect.getsource(anthropic_router._prepare_message)
    assert src.count("check_prefill(") == 1
    assert "validate_context_window" not in src and "plan_for_engine" not in src
