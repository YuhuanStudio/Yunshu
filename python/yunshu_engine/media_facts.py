"""What the route of a picture, speech, recognition or embedding model takes for it, in the descriptor shape of
OpenRouter's image models list (``{"type": "enum", "values"}``, ``{"type": "range", "min", "max"}``,
``{"type": "boolean"}``), read from the engine that would serve it, never from a model's name."""

from __future__ import annotations

import ast
import functools
import importlib.util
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
    from types import SimpleNamespace

    from .arch.formats.picture_families import family_for_path
    from .diffusion_adapters import model_file_dirs, resolve_controlnet_file
    from .image_pipeline import image_engine_class

    try:
        family = family_for_path(path)
        engine: Any = image_engine_class(str(path))
    except ValueError:
        # An undeclared family is a known limitation, not an unreadable checkpoint.
        # Hidden entries still have cards (e.g. the admin's inventory of left-out models).
        return {}
    if family is not None:
        engine = SimpleNamespace()
        family.configure(engine)
    out = {
        "size": _range(
            IMAGE_SIDE_MIN,
            engine.max_side,
            step=IMAGE_SIDE_STEP,
            default="1024x1024",
        ),
        "n": _range(1, 10, default=1),
        "num_inference_steps": _range(1, 100, default=engine.default_steps),
        "seed": _BOOL,
        "output_format": _enum(["png", "jpeg", "webp"], default="png"),
        "output_compression": _range(0, 100, default=100),  # jpeg and webp
        "quality": _enum(["auto", "low", "medium", "high"], default="auto"),
        "stream": _BOOL,
        "background": _enum(
            ["auto", "opaque", "transparent"]
            if engine.supports_transparency
            else ["auto", "opaque"]
        ),
        # pictures /v1/images/edits takes
        "input_references": _range(1, engine.max_references),
        "edit_mode": _enum([engine.edit_mode]),
    }
    if engine.max_references == 0:
        out.pop("input_references")
        out.pop("edit_mode")
    if family is not None and family.operation == "upscale":
        out["softness"] = _range(0, 1, default=0)
        out["num_inference_steps"] = _range(1, 1, default=1)
    if getattr(engine, "supports_prompt_enhancement", False):
        out["enhance_prompt"] = _BOOL
    if engine.max_references and engine.edit_mode == "image_to_image":
        out["denoise_strength"] = _range(0, 1, default=0.6)
    if engine.supports_mask:
        out["mask"] = _BOOL
    if engine.supports_guidance:
        out["guidance_scale"] = _BOOL
    if getattr(engine, "supports_negative_prompt", engine.supports_guidance):
        out["negative_prompt"] = _BOOL
    if engine.supports_control:
        try:
            resolve_controlnet_file(
                model_file_dirs(path, "controlnet"), engine.control_family
            )
        except (ValueError, OSError):
            pass
        else:
            out["control_image"] = _BOOL
    if engine.supports_lora:
        out["lora"] = _BOOL  # <lora:name:weight> in the prompt
    if engine.supports_streaming:
        out["partial_images"] = _range(0, 3, default=0)
    return out


def _package(name: str) -> Path | None:
    """An installed package's directory, found without importing it."""
    spec = importlib.util.find_spec(name)
    return Path(spec.origin).parent if spec and spec.origin else None


def _tree(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"))


def _remapping(utils: Path) -> dict[str, str]:
    for node in _tree(utils).body:
        if isinstance(node, ast.Assign | ast.AnnAssign):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(getattr(t, "id", "") == "MODEL_REMAPPING" for t in targets):
                return dict(ast.literal_eval(node.value))  # type: ignore[arg-type]
    return {}


@functools.lru_cache(maxsize=64)
def _generate_args(family: str) -> frozenset[str] | None:
    """The parameter names of ``Model.generate`` in one mlx-audio family, read from its source: importing 150 modules
    to list a model would keep them, and their libraries, in a server that never speaks."""
    directory = Path(family)
    for source in sorted(directory.rglob("*.py")):
        for node in ast.walk(_tree(source)):
            if not (isinstance(node, ast.ClassDef) and node.name == "Model"):
                continue
            for item in node.body:
                if (
                    isinstance(item, ast.FunctionDef | ast.AsyncFunctionDef)
                    and item.name == "generate"
                ):
                    a = item.args
                    return frozenset(
                        arg.arg for arg in (*a.posonlyargs, *a.args, *a.kwonlyargs)
                    )
    return None


def _audio_generate(
    path: Path, config: dict, category: str
) -> tuple[frozenset[str], str] | None:
    """``(parameters of generate, family)`` for the mlx-audio family that would load this checkpoint (the choice
    ``mlx_audio.utils.get_model_class`` makes), or None."""
    try:
        from mlx_audio.registry import model_type_from_config

        root = _package("mlx_audio")
        if root is None:
            return None
        remapping = _remapping(root / category / "utils.py")
        models = root / category / "models"
        family = model_type_from_config(config) or path.name.split("-")[0].lower()
        if family in remapping:
            family = remapping[family]
        else:
            for part in path.name.lower().split("-"):
                if (models / part).is_dir():
                    family = part
                if part in remapping:
                    family = remapping[part]
                    break
        if not (models / family).is_dir():
            return None
        has = _generate_args(str(models / family))
        return None if has is None else (has, family)
    except Exception:  # noqa: BLE001 - a family that cannot be read says nothing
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
    has, family = found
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
        has = found[0]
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
