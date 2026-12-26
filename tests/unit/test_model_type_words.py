"""LM Studio's and Ollama's routes speak their own words, whatever ``/v1/models`` says."""

from __future__ import annotations

import pytest

from yunshu_engine.arch.formats import engine_kind
from yunshu_engine.model_card import ModelCard
from yunshu_gateway.model_card_formats import ollama_show, openai_model
from yunshu_gateway.routers import lmstudio

OLLAMA = set(
    [
        "completion",
        "tools",
        "vision",
        "embedding",
        "thinking",
        "image",
        "audio",
        "decision",
        "speech",
    ]
)


@pytest.mark.parametrize(
    "kind", sorted({*engine_kind.CARD_KIND_FOR_TYPE.values(), "omni"})
)
def test_ollama_says_only_its_own_words(kind):
    entry = openai_model(ModelCard(id="m", display_name="m", kind=kind))
    assert entry["yunshu"]["kind"] == kind
    assert set(ollama_show(entry["yunshu"])["capabilities"]) <= OLLAMA


@pytest.mark.parametrize(
    "kind,lm",
    [("vlm", "vlm"), ("omni", "vlm"), ("chat", "llm"), ("embedding", "embeddings")],
)
def test_lm_studio_keeps_its_own_words(kind, lm):
    entry = openai_model(ModelCard(id="m", display_name="m", kind=kind))
    assert lmstudio._v0_model(entry)["type"] == lm
