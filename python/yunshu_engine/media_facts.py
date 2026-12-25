"""What the route of a picture, speech, recognition or embedding model takes for it, in the descriptor shape of
OpenRouter's image models list (``{"type": "enum", "values"}``, ``{"type": "range", "min", "max"}``,
``{"type": "boolean"}``), read from the engine that would serve it, never from a model's name."""

from __future__ import annotations

import inspect
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

#: what /v1/images/* accepts for each side of a picture
IMAGE_SIDE_MIN, IMAGE_SIDE_MAX, IMAGE_SIDE_STEP = 64, 2048, 64
SPEECH_FORMATS = ["mp3", "opus", "aac", "flac", "wav", "pcm"]
TRANSCRIPT_FORMATS = ["json", "text", "srt", "vtt", "verbose_json"]


def _enum(values: list, **extra: Any) -> dict:
    return {"type": "enum", "values": values, **extra}


def _range(low: float, high: float, **extra: Any) -> dict:
    return {"type": "range", "min": low, "max": high, **extra}


_BOOL = {"type": "boolean"}


def translates(path: str) -> bool:
    """/v1/audio/translations serves Whisper only (the route's own rule)."""
    return "whisper" in path.lower()


def _picture(path: Path) -> dict:
    from .diffusion_adapters import model_file_dirs, resolve_controlnet_file
    from .image_pipeline import image_engine_class

    engine: Any = image_engine_class(str(path))
    out = {
        "size": _range(
            IMAGE_SIDE_MIN,
            IMAGE_SIDE_MAX,
            step=IMAGE_SIDE_STEP,
            default="1024x1024",
        ),
        "n": _range(1, 10, default=1),
        "num_inference_steps": _range(1, 100, default=engine.default_steps),
        "seed": _BOOL,
        "output_format": _enum(["png"]),
        "background": _enum(
            ["auto", "opaque", "transparent"]
            if engine.supports_transparency
            else ["auto", "opaque"]
        ),
        # pictures /v1/images/edits takes
        "input_references": _range(1, engine.max_references),
    }
    if engine.supports_mask:
        out["mask"] = _BOOL
    if engine.supports_guidance:
        out["negative_prompt"] = _BOOL
        out["guidance_scale"] = _BOOL
    if engine.supports_control:
        try:
            resolve_controlnet_file(model_file_dirs(path, "controlnet"))
        except (ValueError, OSError):
            pass
        else:
            out["control_image"] = _BOOL
    if engine.supports_lora:
        out["lora"] = _BOOL  # <lora:name:weight> in the prompt
    if engine.supports_streaming:
        out["stream"] = _BOOL  # /v1/images/generations/stream
    return out


def _audio_generate(path: Path, config: dict, category: str) -> Any:
    """The ``generate`` of the mlx-audio family that would load this checkpoint (its module is imported, no weights
    are read), or None."""
    try:
        import importlib

        from mlx_audio.registry import model_type_from_config
        from mlx_audio.utils import get_model_class

        utils = importlib.import_module(f"mlx_audio.{category}.utils")
        arch, family = get_model_class(
            model_type_from_config(config) or path.name.split("-")[0].lower(),
            path.name.lower().split("-"),
            category,
            utils.MODEL_REMAPPING,
        )
        model = getattr(arch, "Model", None)
        return None if model is None else (model.generate, family)
    except Exception:  # noqa: BLE001 - a family that cannot be resolved says nothing
        logger.debug("no mlx-audio family for %s", path, exc_info=True)
        return None


def _speech(path: Path, config: dict) -> dict:
    out: dict[str, Any] = {
        "response_format": _enum(SPEECH_FORMATS, default="mp3"),
        "speed": _range(0.25, 4.0, default=1.0),
    }
    if isinstance(config.get("sample_rate"), int):
        out["sample_rate"] = _enum([config["sample_rate"]])
    talker = config.get("talker_config") or {}
    if languages := [k for k in (talker.get("codec_language_id") or {}) if k]:
        out["language"] = _enum(languages)
    found = _audio_generate(path, config, "tts")
    if found is None:
        return out
    generate, family = found
    has = inspect.signature(generate).parameters
    from .speech_traits import speech_traits

    traits = speech_traits(family)
    if "language" not in out and "lang_code" in has:
        out["language"] = _BOOL
    if traits.instruct and "instruct" in has:
        out["instruct"] = _BOOL
    custom = config.get("model_type") == "qwen3_tts" and (
        config.get("tts_model_type", "base") != "base"
    )
    if "ref_audio" in has and not custom:
        out["ref_audio"] = _BOOL  # clones the voice of a recording
    for name in ("temperature", "top_p", "top_k", "repetition_penalty", "max_tokens"):
        if name in has:
            out[name] = _BOOL
    return out


def _recognition(path: Path, config: dict) -> dict:
    out: dict[str, Any] = {
        "response_format": _enum(TRANSCRIPT_FORMATS, default="json"),
        "stream": _BOOL,
        "translate": _BOOL if translates(str(path)) else None,
    }
    languages = config.get("support_languages")
    if isinstance(languages, list) and languages:
        out["language"] = _enum(languages)
    found = _audio_generate(path, config, "stt")
    if found is not None:
        has = inspect.signature(found[0]).parameters
        if "language" not in out and "language" in has:
            out["language"] = _BOOL
        out["timestamp_granularities"] = _enum(
            ["segment", "word"] if "word_timestamps" in has else ["segment"]
        )
    return {k: v for k, v in out.items() if v is not None}


def _embedding(config: dict) -> dict:
    out: dict[str, Any] = {"encoding_format": _enum(["float", "base64"])}
    text = config.get("text_config") or config
    size = text.get("hidden_size") or config.get("hidden_size")
    if isinstance(size, int) and size > 0:
        out["dimensions"] = _range(1, size, default=size)
    return out


def request_parameters(kind: str, path: Path, config: dict) -> dict:
    try:
        if kind == "image":
            return _picture(path)
        if kind == "tts":
            return _speech(path, config)
        if kind == "asr":
            return _recognition(path, config)
        if kind == "embedding":
            return _embedding(config)
    except Exception:  # noqa: BLE001 - a card never fails for a checkpoint it cannot read
        logger.warning("could not read the parameters of %s", path, exc_info=True)
    return {}
