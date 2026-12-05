"""The load probe takes the shapes a request takes: the chat template's tokens, not a bare one-token prompt; and its fallbacks leave no count."""

from __future__ import annotations

from types import SimpleNamespace

from yunshu_engine import fallbacks
from yunshu_engine.engine import Engine


class Tok:
    def apply_chat_template(
        self, messages, tokenize=False, add_generation_prompt=False
    ):
        return "<s>user\nHello<e>\n<s>assistant\n"

    def encode(self, text, add_special_tokens=False):
        return [1] if text == "Hello" else list(range(len(text.split())))


def test_the_probe_prompt_is_the_rendered_chat_turn():
    ids = Engine._probe_prompt_ids(SimpleNamespace(_tokenizer=Tok()))
    assert len(ids) > 1


def test_a_tokenizer_without_a_template_gets_the_bare_prompt():
    class Bare:
        def encode(self, text, add_special_tokens=False):
            return [7]

    assert Engine._probe_prompt_ids(SimpleNamespace(_tokenizer=Bare())) == [7]


def test_fallbacks_made_inside_untraced_are_put_back():
    fallbacks.reset()
    fallbacks.record("kept", "before")
    with fallbacks.untraced():
        fallbacks.record("kept", "again")
        fallbacks.record("probe_only", "x")
    assert fallbacks.counts() == {"kept": {"count": 1, "first": "before"}}


def test_a_fallback_a_real_request_takes_after_the_probe_still_counts_and_logs_first():
    fallbacks.reset()
    with fallbacks.untraced():
        fallbacks.record("qwen4_gdn_prework", "the probe's own call")
    assert fallbacks.counts() == {}
    # first of its kind again: logged
    assert fallbacks.record("qwen4_gdn_prework", "a real request") is True
    assert fallbacks.counts() == {
        "qwen4_gdn_prework": {"count": 1, "first": "a real request"}
    }
    fallbacks.record("qwen4_gdn_prework", "another")
    assert fallbacks.counts()["qwen4_gdn_prework"]["count"] == 2
