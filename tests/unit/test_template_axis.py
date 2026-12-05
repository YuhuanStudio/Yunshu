"""Template axis of the zero-adaptation census (real chat templates, no weights): whatever a model's own template writes for an
assistant turn that reasons and calls a tool must come back through the engine's output parsers as reasoning, content and a call.
A family with no entry anywhere in Yunshu is judged by exactly this."""

from __future__ import annotations

import json

import pytest

from tests.support.template_fixtures import FixtureTokenizer, names
from yunshu_engine import chat_profile, tool_format

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]
CALL = {
    "id": "c1",
    "type": "function",
    "function": {"name": "get_weather", "arguments": {"city": "Paris"}},
}
USER = [{"role": "user", "content": "weather in Paris?"}]


def _assistant_tail(tok: FixtureTokenizer) -> str | None:
    """The text the template writes for the assistant turn (after the conversation up to the user message)."""
    head = tok.apply_chat_template(USER, add_generation_prompt=True, tools=TOOLS)
    full = tok.apply_chat_template(
        [*USER, {"role": "assistant", "content": "", "tool_calls": [CALL]}],
        add_generation_prompt=False,
        tools=TOOLS,
    )
    return full[len(head) :] if full.startswith(head) else None


# Nemotron-omni's template renders no call for an assistant turn (its tools live in a system block): not a case of this test
@pytest.mark.parametrize("name", [n for n in names() if n != "nemotron_omni"])
def test_the_templates_own_tool_call_parses_back(name):
    tok = FixtureTokenizer(name)
    tok.name_or_path = name
    tail = _assistant_tail(tok)
    assert tail is not None and "get_weather" in tail, (
        "the template renders no tool call for an assistant turn"
    )
    calls, _rest = tool_format.parse_tool_output(
        tail, tool_format.formats_for_tokenizer(tok), TOOLS, record=False
    )
    assert [c["name"] for c in calls] == ["get_weather"], tail
    assert json.loads(calls[0]["arguments"]) == {"city": "Paris"}


@pytest.mark.parametrize(
    "name",
    ["qwen3_8", "qwen3_5_small", "gemma4", "glm5_3", "nemotron_omni", "inkling2"],
)
def test_the_profile_names_a_reasoning_wrapper_the_template_uses(name):
    tok = FixtureTokenizer(name)
    p = chat_profile.derive(tok)
    assert p.reasoning_open and p.reasoning_close
    assert (
        p.reasoning_open in tok.chat_template
        or p.source["reasoning"] == "response_template"
    )


class _Inline:
    """A tokenizer over an inline jinja template (a family no table knows)."""

    def __init__(self, template):
        self.chat_template = template
        self.name_or_path = "an-unknown-family"

    def apply_chat_template(self, messages, tokenize=False, **kw):
        from transformers.utils.chat_template_utils import render_jinja_template

        out = render_jinja_template(
            [messages],
            chat_template=self.chat_template,
            bos_token="",
            eos_token="",
            **kw,
        )
        out = out[0] if isinstance(out, tuple) else out
        return out[0] if isinstance(out, list) else out


UNKNOWN = (
    "{% for m in messages %}{% if m.role == 'user' %}[U]{{ m.content }}[/U]"
    "{% elif m.role == 'assistant' %}[A]{{ m.content }}"
    "{% for c in m.tool_calls or [] %}[[CALL]]{{ {'fn': c.function.name, 'params': c.function.arguments} | tojson }}[[/CALL]]{% endfor %}[/A]"
    "{% endif %}{% endfor %}"
)


def test_a_template_no_table_knows_has_its_call_syntax_read_from_the_template():
    tok = _Inline(UNKNOWN)
    assert tool_format.native_format(tok) is None
    fmt = tool_format.formats_for_tokenizer(tok)[0]
    assert (fmt.name, fmt.start, fmt.end) == ("template_probe", "[[CALL]]", "[[/CALL]]")
    text = 'ok [[CALL]]{"fn": "get_weather", "params": {"city": "Paris"}}[[/CALL]]'
    calls, rest = tool_format.parse_tool_output(
        text, tool_format.formats_for_tokenizer(tok), TOOLS, record=False
    )
    assert [c["name"] for c in calls] == ["get_weather"] and json.loads(
        calls[0]["arguments"]
    ) == {"city": "Paris"}
    assert rest.strip() == "ok"


def test_a_template_with_no_readable_call_syntax_probes_to_nothing_once():
    tok = _Inline("{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}")
    assert tool_format.probe_format(tok) is None
    assert tok._yunshu_tool_probe is False
    assert tool_format.formats_for_tokenizer(tok)[0].name != "template_probe"


def test_the_probe_agrees_with_the_table_on_a_hermes_template_and_declines_the_xml_ones():
    qwen25 = FixtureTokenizer("qwen2_5")
    fmt = tool_format.probe_format(qwen25)
    assert fmt is not None and (fmt.start, fmt.end) == ("<tool_call>", "</tool_call>")
    # XML / quoted-call syntaxes: not a JSON object, so nothing is guessed
    for name in ("qwen3_8", "glm5_3", "gemma4"):
        assert tool_format.probe_format(FixtureTokenizer(name)) is None, name
