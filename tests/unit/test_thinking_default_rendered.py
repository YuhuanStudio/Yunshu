"""The thinking default is what the template renders, not one of two spellings (B-278)."""

from __future__ import annotations

import pytest

from yunshu_engine.model_card import thinking_default_on

HEAD = "{% for m in messages %}{{ m.content }}{% endfor %}"


@pytest.mark.parametrize(
    "condition,default",
    [
        ("not (enable_thinking is defined and not enable_thinking)", True),
        ("enable_thinking is not defined or enable_thinking", True),
        ("enable_thinking|default(false)", False),
        ("enable_thinking|default(true)", True),
        ("enable_thinking is defined and enable_thinking", False),
    ],
)
def test_any_spelling_of_the_switch(condition, default):
    template = HEAD + "{% if " + condition + " %}<think>\n{% endif %}"
    assert thinking_default_on(template) is default


def test_a_template_that_needs_more_than_a_turn_reads_the_spelling():
    template = (
        "{{ raise_exception('system only') }}"
        "{% if enable_thinking is undefined or enable_thinking is true %}<think>{% endif %}"
    )
    assert thinking_default_on(template) is True
