"""``model_type`` / ``task`` carry words clients know; our finer kind stays under ``yunshu``."""

from __future__ import annotations

import pytest

from yunshu_engine.arch.formats import engine_kind
from yunshu_engine.model_card import ModelCard
from yunshu_gateway.model_card_formats import model_type_word, ollama_show, openai_model
from yunshu_gateway.routers import lmstudio

SHARED = {
    "chat",
    "stt",
    "tts",
    "image_generation",
    "video_generation",
    "embedding",
    "rerank",
    "realtime",
}
NO_COMMON_WORD = {"ocr", "classifier", "decision", "drafter", "encoder"}


@pytest.mark.parametrize(
    "kind", sorted({*engine_kind.CARD_KIND_FOR_TYPE.values(), "omni"})
)
def test_every_kind_says_a_shared_word_or_its_own(kind):
    entry = openai_model(ModelCard(id="m", display_name="m", kind=kind))
    word = entry["model_type"]
    assert "task" not in entry and word == model_type_word(kind)
    assert word in SHARED or (word == kind and kind in NO_COMMON_WORD)
    assert entry["yunshu"]["kind"] == kind
    said = set(ollama_show(entry["yunshu"])["capabilities"])
    assert said <= {
        "completion",
        "tools",
        "vision",
        "embedding",
        "thinking",
        "image",
        "audio",
        "decision",
        "speech",
    }


@pytest.mark.parametrize(
    "kind,lm",
    [("vlm", "vlm"), ("omni", "vlm"), ("chat", "llm"), ("embedding", "embeddings")],
)
def test_lm_studio_keeps_its_own_words(kind, lm):
    entry = openai_model(ModelCard(id="m", display_name="m", kind=kind))
    assert lmstudio._v0_model(entry)["type"] == lm
