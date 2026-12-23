"""Request guards shared by the generation routes.

Each guard turns a request the loaded model cannot serve into a clear 400,
instead of silently ignoring input or producing garbage text.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

from fastapi import HTTPException

if TYPE_CHECKING:
    from .registry import EngineRegistry

EMBEDDING_ONLY_MESSAGE = (
    "Model '{model}' is an embedding model and only supports /v1/embeddings "
    "(Ollama: /api/embed); it cannot generate text."
)


def is_embedding_only(engine) -> bool:
    """True when the engine serves a sentence-embedding checkpoint (a ``1_Pooling/config.json`` next to the weights)."""
    flag = getattr(engine, "is_embedding_only", None)
    if isinstance(flag, bool):
        return flag
    # Engine.model_name is the path's basename, which names no directory; the full path does.
    name = getattr(engine, "_model_path", None) or getattr(engine, "model_name", None)
    from yunshu_engine.checkpoint_kind import is_embedding_checkpoint

    return is_embedding_checkpoint(name)


def reject_embedding_only(engine, model: str | None = None) -> None:
    """Raise a 400 when a generation route is pointed at an embedding model, or at any other
    engine that writes no text reply (OCR, speech, image): never a 500 from deeper down."""
    from yunshu_engine.modality_engine import ModalityEngine

    if isinstance(engine, ModalityEngine) and not is_embedding_only(engine):
        raise HTTPException(
            status_code=400,
            detail=(
                f"Model '{model or engine.model_name}' is served by "
                f"{type(engine).__name__}, which has no chat interface; use its dedicated "
                "endpoint (e.g. /v1/ocr for OCR)."
            ),
        )
    if engine is not None and is_embedding_only(engine):
        raise HTTPException(
            status_code=400,
            detail=EMBEDDING_ONLY_MESSAGE.format(
                model=model or getattr(engine, "model_name", "") or ""
            ),
        )


def reject_images_for_text_model(engine, has_images: bool) -> None:
    """Raise a 400 when image input reaches an engine that cannot see images."""
    if not has_images or engine is None:
        return
    from yunshu_engine.engine import Engine

    try:
        from yunshu_engine.omni_engine import OmniEngine
    except Exception:  # pragma: no cover
        OmniEngine = ()  # type: ignore[assignment,misc]
    if isinstance(engine, (Engine, OmniEngine)):
        return
    raise HTTPException(
        status_code=400,
        detail=(
            "This model does not accept image input (it is not a vision-language "
            "model); remove the image blocks or load a VLM."
        ),
    )


_MODALITY = {
    "tts": ("synthesize speech", "a text-to-speech model such as Qwen3-TTS"),
    "asr": ("transcribe audio", "a speech-to-text model such as whisper or Qwen3-ASR"),
    "image": ("generate or edit images", "an image model such as Z-Image-Turbo"),
    "ocr": (
        "read text from images",
        "a vision or OCR model such as Qwen3.5 or GLM-OCR",
    ),
}


def wrong_modality_detail(
    registry: EngineRegistry, kind: str, requested: str | None = None
) -> str | None:
    """Why a single-model server cannot serve an audio / image route, or None.

    `yunshu serve -m M` answers every request with M whatever the `model` field says, so a
    "model not found" for a speech or image request is false: the model is there, it is a chat
    model. Name what is served and what to start instead. None in multi-model mode (an unknown
    model really is not found there)."""
    if kind not in _MODALITY or registry.model_manager is not None:
        return None
    engine = registry.get_engine()
    if engine is None:
        return None
    served = (
        os.path.basename(str(getattr(engine, "model_name", "") or "")) or "(unnamed)"
    )
    action, example = _MODALITY[kind]
    return (
        f"The model this server is serving ('{served}') cannot {action}. Start a server "
        f"with {example} (yunshu serve -m <model>), or serve several with --models-dir."
    )


def validate_forced_tools(engine, tools, choice, parallel=True):
    """Convert an unsupported forced call into a 400 before streaming starts."""
    validate = getattr(engine, "validate_forced_tools", None)
    if callable(validate):
        try:
            validate(tools, choice, parallel)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
