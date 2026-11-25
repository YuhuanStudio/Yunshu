"""One idle probe (model_manager.idle_state) backs the non-forced unload, the LRU selector and fit_check, and
every engine the manager keeps resident satisfies the ResidentModel protocol."""

from __future__ import annotations

import asyncio

import pytest

from tests.support.memory_ledger import charge

from yunshu_engine.model_manager import ModelEntry, ModelManager, ModelType, idle_state

GB = 1 << 30


class _Eng:
    def __init__(self, active):
        self._a = active

    def has_active_requests(self):
        return self._a


class _Broken:
    def has_active_requests(self):
        raise RuntimeError("boom")


def test_idle_state_three_answers():
    assert idle_state(_Eng(False)) == "idle"
    assert idle_state(_Eng(True)) == "active"
    assert idle_state(object()) == "unknown"
    assert idle_state(None) == "unknown"
    assert idle_state(_Broken()) == "unknown"


def test_every_resident_engine_class_has_the_protocol_members():
    from yunshu_engine.asr_engine import ASREngine
    from yunshu_engine.decision_engine import DecisionEngine
    from yunshu_engine.engine import Engine
    from yunshu_engine.image_engine import ImageGenEngine
    from yunshu_engine.ocr_engine import OCREngine
    from yunshu_engine.scoring_engine import TextScoringEngine
    from yunshu_engine.tts_engine import TTSEngine
    from yunshu_engine.vl_embedding_engine import VLEmbeddingEngine

    for cls in (
        Engine,
        DecisionEngine,
        ASREngine,
        ImageGenEngine,
        OCREngine,
        TextScoringEngine,
        TTSEngine,
        VLEmbeddingEngine,
    ):
        for name in ("is_loaded", "start", "stop", "has_active_requests"):
            assert hasattr(cls, name), f"{cls.__name__}.{name}"


@pytest.mark.parametrize(
    "engine,unloads", [(_Eng(False), True), (_Eng(True), False), (object(), False)]
)
def test_non_forced_unload_needs_a_proof_of_idle(engine, unloads):
    m = ModelManager()
    m._entries["x"] = ModelEntry(
        "x", "/x", ModelType.LLM, estimated_bytes=GB, engine=engine, is_loaded=True
    )
    charge(m, "x")
    try:
        done = asyncio.run(m._unload_model_locked("x"))
    except (
        Exception
    ):  # an unload that proceeds may trip over the fake engine's missing stop()
        done = True
    assert done is unloads


def test_model_manager_uses_only_the_resident_model_contract():
    """The manager's own code reaches a resident engine only through ``ResidentModel`` members (plus the two
    ``getattr`` probes of the model / LoRA manager done at unload); an ``entry.engine.<other>`` call would tie
    it to one engine class."""
    import re
    from pathlib import Path

    src = (
        Path(__file__).resolve().parents[2]
        / "python/yunshu_engine/model_manager.py"
    ).read_text()
    used = set(re.findall(r"(?<!\w)(?:entry|victim|v)\.engine\.(\w+)", src))
    assert used <= {"start", "stop", "has_active_requests", "is_loaded"}, used
