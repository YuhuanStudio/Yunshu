"""A template whose switch only turns thinking off (GLM): the default is "on" (nothing is
prefilled, the model may open a block itself), and no prompt opens one for it, so the reply's
text is not read as reasoning before the model says so."""

from __future__ import annotations

from yunshu_engine.model_card import _render_switch, thinking_default_on

# the generation prompt and the /nothink tail of the GLM templates
GLM = (
    "{% for m in messages %}<|user|>\n{{ m.content }}"
    "{{ '/nothink' if (enable_thinking is defined and not enable_thinking) else '' }}"
    "{% endfor %}<|assistant|>\n"
    "{{ '<think></think>\n' if (enable_thinking is defined and not enable_thinking) else '' }}"
)


def test_the_unset_prompt_opens_no_block():
    assert thinking_default_on(GLM) is True
    for prompt in _render_switch(GLM).values():
        # the engine reads "in a think block" from an unclosed <think> at the prompt's end
        assert prompt.rfind("<think>") <= prompt.rfind("</think>")
