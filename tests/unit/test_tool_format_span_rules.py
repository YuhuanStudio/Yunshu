"""Frozen oracle: the name-keyed end-marker search the span-rule table replaced."""

from __future__ import annotations

import json

import pytest

from yunshu_engine import tool_format as tf
from yunshu_engine.tool_format import ToolFormat, _inside_string


def _old_span_end(
    text: str, fmt: ToolFormat, body_start: int
) -> tuple[int, int] | None:
    """(body_end, span_end) of a call whose body starts at ``body_start``, or
    None when its end marker has not arrived yet."""
    if fmt.end:
        ends = []
        for marker in (fmt.end, *fmt.alternate_ends):
            idx = text.find(marker, body_start)
            while idx >= 0:
                quoted = False
                if fmt.name in (
                    "hermes",
                    "yunshu_json",
                    "harmony",
                    "deepseek",
                    "kimi_k2",
                    "pythonic",
                ):
                    quoted = _inside_string(
                        text[body_start:idx], pythonic=fmt.name == "pythonic"
                    )
                raw_parameter = {
                    "glm47": ("<arg_value>", "</arg_value>"),
                    "deepseek_v32": ("<｜DSML｜parameter ", "</｜DSML｜parameter>"),
                    "deepseek_v4": ("<｜DSML｜parameter ", "</｜DSML｜parameter>"),
                }.get(fmt.name)
                if raw_parameter is not None:
                    prefix = text[body_start:idx]
                    quoted = prefix.rfind(raw_parameter[0]) > prefix.rfind(
                        raw_parameter[1]
                    )
                if not quoted:
                    ends.append((idx, marker))
                    break
                idx = text.find(marker, idx + len(marker))
        if not ends:
            return None
        idx, marker = min(ends)
        return idx, idx + len(marker)
    if fmt.name == "mistral":
        body = text[body_start:]
        args_at = -1 if body.lstrip().startswith(("[", "{")) else body.find("[ARGS]")
        offset = args_at + len("[ARGS]") if args_at >= 0 else 0
        leading = len(body[offset:]) - len(body[offset:].lstrip())
        offset += leading
        try:
            _, size = json.JSONDecoder().raw_decode(body, offset)
        except ValueError:
            return None
        return body_start + size, body_start + size
    idx = text.find("\n", body_start)
    return None if idx < 0 else (idx, idx + 1)


def _fmt(name, start, end, alternate=()):
    return ToolFormat(name, start, end, lambda b, t: [], alternate_ends=alternate)


FORMATS = [
    tf.HERMES,
    tf.DEEPSEEK,
    tf.KIMI,
    tf.GLM,
    tf.MISTRAL,
    tf.PYTHONIC_TAGGED,
    tf.HARMONY,
    tf.DSML,
    tf.DSML_V4,
    tf.INJECTED_JSON,
    tf.PYTHONIC,
    tf.JSON_MESSAGE,
]
BODIES = [
    "x",
    '{"a": "</tool_call>"} </tool_call> tail',
    '{"a": 1}</tool_call>',
    "<arg_value>1</tool_call>2</arg_value></tool_call>",
    "<arg_value>1</tool_call>",
    "<｜DSML｜parameter a>x</｜DSML｜function_calls></｜DSML｜parameter></｜DSML｜function_calls>",
    "<｜DSML｜parameter a>x</｜DSML｜tool_calls>",
    '[ARGS]{"a": 1}\nmore',
    '{"a": [1,2]} rest',
    '[{"name": "f"}]',
    "f(a='<|tool_call_end|>')<|tool_call_end|>",
    "<|call|> x <|end|> y <|return|>",
    '"<|tool_calls_section_end|>" <|tool_calls_section_end|>',
    '"<｜tool▁calls▁end｜>" <｜tool▁calls▁end｜>',
    "no end here",
    "",
]


@pytest.mark.parametrize("fmt", FORMATS, ids=lambda f: f.name)
@pytest.mark.parametrize("body", BODIES)
def test_span_end_matches_the_frozen_name_keyed_search(fmt, body) -> None:
    for start in (0, 1):
        assert tf._span_end(body, fmt, start) == _old_span_end(body, fmt, start)


def test_rules_are_resolved_by_name_for_any_constructed_format() -> None:
    assert _fmt("glm47", "a", "b").span.raw_parameter == ("<arg_value>", "</arg_value>")
    assert _fmt("mistral", "a", "").span.json_end
    assert _fmt("pythonic", "a", "b").span.quote == "pythonic"
    assert _fmt("other", "a", "b").span == tf.SpanRule()
