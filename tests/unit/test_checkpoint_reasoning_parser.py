"""Unlisted marker formats use the same checkpoint profile as the token driver."""

from types import SimpleNamespace

import pytest

from tests.support.template_fixtures import FixtureTokenizer
from yunshu_engine import chat_profile, reasoning_parser
from yunshu_gateway.streaming import extract_thinking


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    monkeypatch.setattr(reasoning_parser, "_CHECKPOINT", {})
    monkeypatch.setattr(reasoning_parser, "_DECLARED", {})


@pytest.mark.parametrize(
    "opening,closing",
    [
        ("<ernie:think>", "</ernie:think>"),
        ("<think:opensource>", "</think:opensource>"),
    ],
)
def test_namespaced_tokens_are_declared_without_a_model_name_hint(opening, closing):
    tok = SimpleNamespace(
        get_added_vocab=lambda: {opening: 1, closing: 2},
        chat_template=opening + closing,
    )
    profile = chat_profile.derive(tok)
    assert (profile.reasoning_open, profile.reasoning_close) == (opening, closing)
    reasoning_parser.declare_reasoning_format(
        "renamed-model", tok.chat_template, "unknown", profile=profile
    )
    for text in (
        opening + "思考😀" + closing + "answer",
        "思考😀" + closing + "answer",
    ):
        assert extract_thinking(text, "renamed-model") == ("思考😀", "answer")
    assert extract_thinking(opening + "cut", "renamed-model") == ("cut", "")
    # A reload that declares no markers must remove the old declaration.
    reasoning_parser.declare_reasoning_format("renamed-model", "", "unknown")
    assert (
        reasoning_parser.get_reasoning_parser("renamed-model").family_name()
        == "generic"
    )


def test_inkling_frames_keep_reasoning_out_of_content_and_preserve_call_markup():
    tok = FixtureTokenizer("inkling2")
    profile = chat_profile.derive(tok)
    reasoning_parser.declare_reasoning_format(
        "renamed-model", tok.chat_template, "inkling2_loop", profile=profile
    )
    thought = "<|message_model|><|content_thinking|>思考😀<|end_message|>"
    answer = "<|message_model|><|content_text|>answer<|end_message|>"
    call = '<|message_model|>f<|content_invoke_tool_json|>{"name":"f","args":{}}<|end_message|>'
    assert extract_thinking(thought + answer, "renamed-model") == ("思考😀", "answer")
    assert extract_thinking(thought + call, "renamed-model") == ("思考😀", call)
    assert extract_thinking(thought[: -len("<|end_message|>")], "renamed-model") == (
        "思考😀",
        "",
    )
    assert extract_thinking(answer, "renamed-model") == ("", "answer")
