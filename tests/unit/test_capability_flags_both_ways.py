"""What a model card says it has is accepted; what it says it lacks is a 400 naming the field
(B-146)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from yunshu_engine import capability_contract as cc

FORMS = {
    "json_object": {"response_format": {"type": "json_object"}},
    "json_schema": {"guided_json": {"type": "object"}},
    "regex": {"guided_regex": "a+"},
    "choice": {"guided_choice": ["a"]},
    "grammar": {"grammar": {"type": "cfg", "grammar": "start: X"}},
}


def _card(**over):
    base = dict(
        kind="chat",
        family="f",
        architecture="A",
        input_modalities=["text"],
        output_modalities=["text"],
        structured_output={k: True for k in FORMS},
        logprobs={"supported": True},
        tools={},
        speculative={},
        reasoning={},
        embeddings=None,
        prefix_cache={},
        context={},
        max_output_tokens=10,
    )
    return SimpleNamespace(**{**base, **over})


@pytest.fixture(autouse=True)
def _llg(monkeypatch):
    monkeypatch.setattr(cc, "_llguidance", lambda: True)


@pytest.mark.parametrize("flag", list(FORMS))
def test_each_structured_flag_is_held_both_ways(flag):
    assert cc.unsupported(_card(), FORMS[flag]) == []
    off = {k: k != flag for k in FORMS}
    [why] = cc.unsupported(_card(structured_output=off), FORMS[flag])
    assert flag in why


def test_logprobs_and_a_grammar_without_its_engine(monkeypatch):
    assert cc.unsupported(_card(), {"logprobs": True}) == []
    assert cc.unsupported(_card(logprobs={"supported": False}), {"logprobs": True})
    monkeypatch.setattr(cc, "_llguidance", lambda: False)
    [why] = cc.unsupported(_card(), FORMS["grammar"])
    assert "llguidance" in why
