"""Kill tests for yunshu_gateway/request_common.py, yunshu_gateway/wire/request.py and
yunshu_gateway/wire/parsers/sampled.py."""

from __future__ import annotations

import pydantic
import pytest

from yunshu_gateway.request_common import RequestCommon
from yunshu_gateway.wire.parsers import sampled
from yunshu_gateway.wire.request import (
    RequestError,
    native_tool_kwargs,
    validate_logit_bias,
)


def test_dry_allowed_length_upper_bound_is_4096():
    assert RequestCommon(dry_allowed_length=4096).dry_allowed_length == 4096
    with pytest.raises(pydantic.ValidationError):
        RequestCommon(dry_allowed_length=4097)


def test_dry_allowed_length_lower_bound_is_1():
    assert RequestCommon(dry_allowed_length=1).dry_allowed_length == 1
    with pytest.raises(pydantic.ValidationError):
        RequestCommon(dry_allowed_length=0)


def test_dry_sequence_breakers_max_is_64():
    assert (
        len(RequestCommon(dry_sequence_breakers=["x"] * 64).dry_sequence_breakers) == 64
    )
    with pytest.raises(pydantic.ValidationError):
        RequestCommon(dry_sequence_breakers=["x"] * 65)


def test_logit_bias_bounds_are_inclusive():
    validate_logit_bias({"5": -100.0})
    validate_logit_bias({"5": 100.0})
    with pytest.raises(RequestError):
        validate_logit_bias({"5": -100.5})
    with pytest.raises(RequestError):
        validate_logit_bias({"5": 100.5})


def test_forced_dict_tool_choice_carries_tool_choice_fields():
    tools = [{"type": "function", "function": {"name": "f"}}]
    tc = {"type": "function", "name": "f"}
    assert native_tool_kwargs(tools, tc, True, only_when_forced=True) == {
        "tools": tools,
        "tool_choice": tc,
        "parallel_tool_calls": True,
    }


def test_non_forced_tool_choice_keeps_only_tools():
    tools = [{"type": "function", "function": {"name": "f"}}]
    assert native_tool_kwargs(tools, "auto", True, only_when_forced=True) == {
        "tools": tools
    }


def test_sampled_parse_defaults_priority_to_engine_default_zero():
    req = sampled.parse({}, max_tokens=8)
    assert req.priority == 0
    assert req.max_tokens == 8
