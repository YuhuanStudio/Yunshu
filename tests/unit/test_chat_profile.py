"""``chat_profile.derive`` reads a model's chat format from its tokenizer + template: parity with what the engine took from name-keyed
tables for the tier-1 templates (the shadow step: no consumer switches before this holds), and the Inkling-2 oracle with no Yunshu
family entry."""

from __future__ import annotations

import pytest

from tests.support.template_fixtures import FixtureTokenizer
from yunshu_engine import chat_profile

THINK = ("<think>", "</think>")
# name -> (reasoning pair, label, thinking default, effort levels, effort default, turn end)
EXPECTED = {
    "qwen3_8": (THINK, None, True, ("low", "medium", "xhigh"), "xhigh", "<|im_end|>"),
    "qwen3_5_small": (THINK, None, False, (), None, "<|im_end|>"),
    "gemma4": (("<|channel>", "<channel|>"), "thought", False, (), None, "<turn|>"),
    "glm5_3": (THINK, None, None, None, None, None),
    "nemotron_omni": (THINK, None, True, (), None, "<|im_end|>"),
    "qwen2_5": ((None, None), None, None, (), None, "<|im_end|>"),
}


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_profile_matches_the_tables_it_replaces(name):
    pair, label, default, levels, effort_default, turn_end = EXPECTED[name]
    p = chat_profile.derive(FixtureTokenizer(name))
    assert (p.reasoning_open, p.reasoning_close) == pair
    assert p.reasoning_label == label
    assert p.thinking_default is default
    if levels is not None:
        assert p.effort_levels == levels
        assert p.effort_default == effort_default
    if turn_end is not None:
        assert p.turn_end == turn_end


@pytest.mark.parametrize("name", ["qwen3_8", "qwen3_5_small"])
def test_levels_and_default_equal_the_regex_readers(name):
    """The probe and the regexes of model_card agree on the templates both can read."""
    from yunshu_engine.model_card import reasoning_levels, thinking_default_on

    tok = FixtureTokenizer(name)
    p = chat_profile.derive(tok)
    levels, default = reasoning_levels(tok.chat_template)
    assert set(p.effort_levels) == set(levels)
    assert p.effort_default == default
    assert p.thinking_default == thinking_default_on(tok.chat_template)


def test_prompt_preopens_follows_the_default():
    assert chat_profile.derive(FixtureTokenizer("qwen3_8")).prompt_preopens is True
    assert (
        chat_profile.derive(FixtureTokenizer("qwen3_5_small")).prompt_preopens is False
    )


def test_inkling2_from_response_template_alone():
    """No Traits, no tool format, no name hint: everything W-INKLING2 declared comes from tokenizer_config's response_template."""
    p = chat_profile.derive(FixtureTokenizer("inkling2"))
    assert (p.reasoning_open, p.reasoning_close) == (
        "<|content_thinking|>",
        "<|end_message|>",
    )
    assert p.source["reasoning"] == "response_template"
    f = p.frame
    assert f is not None
    assert f.header == "<|message_model|>"
    assert f.close == "<|end_message|>"
    assert f.kinds["tool_calls"] == ("<|content_invoke_tool_json|>",)
    assert set(f.kinds["content"]) == {
        "<|content_text|>",
        "<|content_tool_error|>",
        "<|content_invoke_tool_text|>",
    }
    assert p.effort_levels == (
        "none",
        "minimal",
        "low",
        "medium",
        "high",
        "xhigh",
        "max",
    )
    assert p.effort_default == "high"


def test_a_broken_template_never_raises():
    class Broken:
        chat_template = "{% if %}"
        response_template = None

        def get_added_vocab(self):
            return {"<think>": 1, "</think>": 2}

        all_special_tokens: list = []

        def apply_chat_template(self, *a, **k):
            raise ValueError("bad template")

    p = chat_profile.derive(Broken())
    assert (p.reasoning_open, p.reasoning_close) == THINK
    assert p.thinking_switch is None and "render" in p.misses
    assert chat_profile.derive(None).misses == ["no tokenizer"]
