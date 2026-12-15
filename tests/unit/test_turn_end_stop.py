"""The token a chat template writes after an assistant turn stops generation when the tokenizer / generation config did not name it."""

from __future__ import annotations

from types import SimpleNamespace

from yunshu_engine import chat_profile
from yunshu_engine.engine_prompt import PromptMixin


class Tok:
    eos_token_id = 2

    def encode(self, text, add_special_tokens=False):
        return {"<turn_end>": [77], "<|im_end|>": [2]}.get(text, [5, 6])


def _eos(profile, tmp_path):
    eng = SimpleNamespace(
        _tokenizer=Tok(),
        _config={},
        _model_path=str(tmp_path),
        _chat_profile=lambda: profile,
    )
    eng._add_template_turn_end = lambda ids: PromptMixin._add_template_turn_end(
        eng, ids
    )
    eng._add_encoder_stops = lambda ids: PromptMixin._add_encoder_stops(eng, ids)
    return PromptMixin._get_eos_ids(eng)


def test_an_unnamed_turn_end_is_added(tmp_path):
    assert _eos(chat_profile.ChatProfile(turn_end="<turn_end>"), tmp_path) == [2, 77]


def test_a_named_turn_end_framed_families_and_multi_token_ends_change_nothing(tmp_path):
    assert _eos(chat_profile.ChatProfile(turn_end="<|im_end|>"), tmp_path) == [2]
    framed = chat_profile.ChatProfile(
        turn_end="<turn_end>", frame=chat_profile.MessageFrame("<h>", {}, "<e>")
    )
    assert _eos(framed, tmp_path) == [2]
    assert _eos(chat_profile.ChatProfile(turn_end="<not one token>"), tmp_path) == [2]
