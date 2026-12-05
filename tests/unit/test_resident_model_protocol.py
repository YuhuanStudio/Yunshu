"""The ResidentModel contract (engine_protocols): every engine class the ModelManager can build conforms, and
its ``needs_kv`` agrees with the ModelType data the load-time memory check reads before an engine exists."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from yunshu_engine.engine_protocols import ResidentModel
from yunshu_engine.model_manager import ModelType

ENGINE_DIR = Path(__file__).resolve().parents[2] / "python" / "yunshu_engine"


def _classes():
    from yunshu_engine.asr_engine import ASREngine
    from yunshu_engine.decision_engine import DecisionEngine
    from yunshu_engine.engine import Engine
    from yunshu_engine.image_engine import ImageGenEngine
    from yunshu_engine.ocr_engine import OCREngine
    from yunshu_engine.scoring_engine import TextScoringEngine
    from yunshu_engine.tts_engine import TTSEngine
    from yunshu_engine.vl_embedding_engine import VLEmbeddingEngine

    return [
        (Engine, ModelType.LLM),
        (Engine, ModelType.VLM),
        (DecisionEngine, ModelType.DECISION),
        (ASREngine, ModelType.ASR),
        (TTSEngine, ModelType.TTS),
        (ImageGenEngine, ModelType.IMAGE_GEN),
        (OCREngine, ModelType.OCR),
        (TextScoringEngine, ModelType.RERANKER),
        (VLEmbeddingEngine, ModelType.EMBEDDING),
    ]


@pytest.mark.parametrize(
    "cls,mtype", _classes(), ids=lambda v: getattr(v, "__name__", str(v))
)
def test_engine_conforms_and_needs_kv_matches_the_model_type(cls, mtype):
    for name in ("is_loaded", "start", "stop", "has_active_requests", "needs_kv"):
        assert hasattr(cls, name), f"{cls.__name__}.{name}"
    assert cls.needs_kv is mtype.needs_kv


def test_resident_model_lives_in_engine_protocols_only():
    """One definition, in engine_protocols (not a second one beside ModalityEngine)."""
    defs = [
        p.name
        for p in ENGINE_DIR.glob("*.py")
        if any(
            isinstance(n, ast.ClassDef) and n.name == "ResidentModel"
            for n in ast.parse(p.read_text()).body
        )
    ]
    assert defs == ["engine_protocols.py"]


def test_runtime_check_sees_needs_kv():
    class _Ok:
        is_loaded = True
        needs_kv = False

        async def start(self): ...
        async def stop(self): ...
        def has_active_requests(self):
            return False

    class _NoKv:
        is_loaded = True

        async def start(self): ...
        async def stop(self): ...
        def has_active_requests(self):
            return False

    assert isinstance(_Ok(), ResidentModel)
    assert not isinstance(_NoKv(), ResidentModel)
