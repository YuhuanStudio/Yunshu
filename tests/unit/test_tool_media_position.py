"""B-490: a template that writes a tool result's image after closing the result gets the image in a user turn."""

from __future__ import annotations

import pytest

from yunshu_engine.engine_prompt import PromptMixin

pytest.importorskip("jinja2")


class _Tokenizer:
    def __init__(self, template: str) -> None:
        self.chat_template = template

    def apply_chat_template(
        self, messages, tokenize=False, add_generation_prompt=False
    ):
        import jinja2

        return (
            jinja2.Environment()
            .from_string(self.chat_template)
            .render(messages=messages)
        )


_BODY = (
    "{% for m in messages %}{% if m.role == 'tool' %}<tool_response>"
    "{% if m.content is string %}{{ m.content }}{% else %}"
    "{% for p in m.content %}{% if p.type == 'text' %}{{ p.text }}{% endif %}{% endfor %}{% endif %}"
)
_IMAGE = (
    "{% if m.content is not string %}{% for p in m.content %}{% if p.type == 'image' %}<|image|>"
    "{% endif %}{% endfor %}{% endif %}"
)
OUTSIDE = _BODY + "<tool_response|>" + _IMAGE + "{% endif %}{% endfor %}"
INSIDE = _BODY + _IMAGE + "\n</tool_response>{% endif %}{% endfor %}"


def _engine(template: str) -> PromptMixin:
    engine = PromptMixin()
    engine._tokenizer = _Tokenizer(template)
    return engine


def _results(*n: int) -> list[dict]:
    return [
        {
            "role": "tool",
            "tool_call_id": str(i),
            "content": [{"type": "text", "text": f"r{i}"}, {"type": "image"}],
        }
        for i in n
    ]


def test_an_image_written_after_the_result_moves_to_a_following_user_turn():
    messages = [
        {"role": "user", "content": "go"},
        *_results(1, 2),
        {"role": "assistant", "content": "ok"},
    ]
    out = _engine(OUTSIDE)._tool_media_to_user_turn(messages)
    assert [m["role"] for m in out] == ["user", "tool", "tool", "user", "assistant"]
    assert [m["content"] for m in out[1:3]] == ["r1", "r2"]
    assert out[3]["content"] == [{"type": "image"}, {"type": "image"}]


def test_an_image_written_inside_the_result_stays():
    messages = [{"role": "user", "content": "go"}, *_results(1)]
    assert _engine(INSIDE)._tool_media_to_user_turn(messages) is messages


def test_a_result_of_a_picture_alone_keeps_a_word_for_the_call():
    messages = [{"role": "tool", "tool_call_id": "1", "content": [{"type": "image"}]}]
    out = _engine(OUTSIDE)._tool_media_to_user_turn(messages)
    assert out == [
        {"role": "tool", "tool_call_id": "1", "content": "[image result]"},
        {"role": "user", "content": [{"type": "image"}]},
    ]
