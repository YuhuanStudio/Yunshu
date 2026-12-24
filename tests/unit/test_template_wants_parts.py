"""A chat template that writes only list content still gets the message's text (B-585).

SmolVLM's template walks ``message["content"]`` and prints the parts of type text: a string content printed nothing, so
every request reached the model as an empty turn.
"""

import pytest

from yunshu_engine.engine_prompt import PromptMixin
from yunshu_verify import paths


class Parts:
    """The template's shape: only a list of parts is written."""

    chat_template = "{% if line['type'] == 'text' %}"

    def apply_chat_template(self, messages, **kw):
        out = ""
        for m in messages:
            parts = m["content"] if isinstance(m["content"], list) else []
            out += f"{m['role']}: " + "".join(p["text"] for p in parts) + "\n"
        return out


class Strings:
    def apply_chat_template(self, messages, **kw):
        return "".join(f"{m['role']}: {m['content']}\n" for m in messages)


def _render(tokenizer, content):
    engine = PromptMixin.__new__(PromptMixin)
    engine._thinking_off_effort = lambda *a: {}
    messages = [{"role": "user", "content": content}]
    return engine._render_chat(tokenizer.apply_chat_template, messages, None, None)


def test_the_text_reaches_a_template_that_wants_parts():
    assert _render(Parts(), "what is this") == "user: what is this\n"


def test_a_template_that_writes_strings_gets_them_unchanged():
    assert _render(Strings(), "what is this") == "user: what is this\n"
    mixed = Strings()
    mixed.chat_template = "{{ message.type }}"
    engine = PromptMixin.__new__(PromptMixin)
    assert not engine._template_wants_parts(mixed.apply_chat_template)
    assert engine._template_wants_parts(Parts().apply_chat_template)


@pytest.mark.parametrize("name", ["mlx-community/SmolVLM-256M-Instruct-bf16"])
def test_the_real_template_carries_the_text(name):
    path = paths.MODELS_PRIMARY / name
    if not (path / "tokenizer_config.json").is_file():
        pytest.skip(f"{name} is not on this machine")
    transformers = pytest.importorskip("transformers")
    tokenizer = transformers.AutoTokenizer.from_pretrained(str(path))
    assert "what is this" in _render(tokenizer, "what is this")


def test_a_string_form_behind_the_templates_own_indentation_is_handed_over_as_parts():
    class Indented:
        chat_template = "{% if chunk['type'] == 'text' %}"

        def apply_chat_template(self, messages, **kw):
            return "".join(
                f"<u>{m['content'][0]['text']}</u>"
                if isinstance(m["content"], list)
                else f"<u>\n        {m['content']}</u>"
                for m in messages
            )

    assert _render(Indented(), "what is this") == "<u>what is this</u>"
