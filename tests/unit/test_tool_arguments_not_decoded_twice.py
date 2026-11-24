"""Tool-call arguments that are already typed (dict) must not be JSON-decoded again."""

import json

from yunshu_gateway.wire.fold import parse_arguments
from yunshu_gateway.wire.parsers.openai_messages import ToolCallFunction


def test_chat_request_accepts_dict_arguments():
    fn = ToolCallFunction(name="add", arguments={"a": 2, "b": 3})
    assert json.loads(fn.arguments) == {"a": 2, "b": 3}


def test_chat_request_string_arguments_unchanged():
    fn = ToolCallFunction(name="add", arguments='{"a": 2}')
    assert fn.arguments == '{"a": 2}'


def test_ollama_output_keeps_dict_arguments():
    assert parse_arguments({"a": 2}) == {"a": 2}


def test_ollama_output_decodes_string_once():
    inner = json.dumps({"s": '{"x": 1}'})
    assert parse_arguments(inner) == {"s": '{"x": 1}'}
