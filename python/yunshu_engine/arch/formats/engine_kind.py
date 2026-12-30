"""Engine-kind names for model detection: the mlx-lm / mlx-vlm model_type remap and lists, and the embedding engine per model_type.

``model_manager`` asks these lookups instead of carrying the names. Every lookup is exact: callers normalise the
model_type the way they always did (``_detect_model_type`` lower-cases and swaps ``-`` for ``_``; the embedding
check compares the raw config value), and nothing here changes that.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

# mlx-lm's MODEL_REMAPPING (subset we need to replicate for probing): model_type -> the name mlx-lm / mlx-vlm import.
MODEL_TYPE_REMAP: dict[str, str] = {
    "mistral": "llama",
    "llava": "mistral3",
    "phi-msft": "phixtral",
    "falcon_mamba": "mamba",
    "joyai_llm_flash": "deepseek_v3",
    "kimi_k2": "deepseek_v3",
    "qwen2_5_vl": "qwen2_vl",
    "minimax_m2": "minimax",
    "iquestcoder": "llama",
}

# Remapped model types that are vision-language models whatever their config says.
VISION_TYPES: tuple[str, ...] = (
    "qwen2_vl",
    "qwen3_vl",
    "qwen3_vl_moe",
    "mistral3",
    "pixtral",
)

# Architecture-name keywords (matched against the lower-cased architecture) that mark a vision model.
VISION_ARCH_KEYWORDS: tuple[str, ...] = (
    "vl",
    "vision",
    "omni",
    "florence",
    "pixtral",
)

# Diffusion model_types (image generation).
DIFFUSION_TYPES: tuple[str, ...] = (
    "flux",
    "sd3",
    "sdxl",
    "z_image",
    "stable-diffusion",
    "lance",
)

# Diffusion language models (parallel denoising decode): mlx-vlm installs them, but the autoregressive round
# driver would decode them as an ordinary LLM / VLM and emit garbage, so a load names the type and refuses.
DIFFUSION_LM_TYPES: tuple[str, ...] = (
    "diffusion_gemma",
    "llada2_moe",
    "nemotron_labs_diffusion",
    "sdar",
)

# Directory-name substrings that mark an image-generation model when the config says nothing more.
IMAGE_NAME_HINTS: tuple[str, ...] = ("image", "flux", "z-image", "seedvr2")

# Gemma-4 assistant drafters: a model_type starting with the prefix and containing the marker loads as a VLM.
ASSISTANT_VLM_PREFIX = "gemma4"
ASSISTANT_VLM_MARKER = "assistant"

# Embedding model_type -> (module, class) of the engine that serves it; the module is imported when the engine is built.
EMBEDDING_ENGINES: dict[str, tuple[str, str]] = {
    "embedding_gemma2": ("gemma_embedding_engine", "GemmaEmbeddingEngine"),
    # sentence encoders (bge, e5, MiniLM, gte); a checkpoint with a classification head is routed before this table
    **dict.fromkeys(
        ("bert", "roberta", "xlm-roberta", "xlm_roberta", "modernbert"),
        ("encoder_embedding_engine", "EncoderEmbeddingEngine"),
    ),
}

# --- modality classification (the kind names are ModelType member names; model_manager maps them) ----------------------

# Architecture-name keywords (case-sensitive, as in the config) of diffusion / depth pipelines.
DIFFUSION_ARCH_KEYWORDS: tuple[str, ...] = ("Transformer2D", "Lance", "DepthAnything")

# Exact model_types per speech modality.
ASR_TYPES: tuple[str, ...] = ("whisper", "qwen3_asr", "parakeet", "qwen2_audio")
TTS_TYPES: tuple[str, ...] = ("qwen3_tts", "kokoro", "chatterbox", "fish_drama3")

# Substring rules on a model_type, tried in this order: first match wins.
TYPE_KEYWORD_RULES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("tts", "voice", "speech_synthes"), "TTS"),
    (("whisper", "asr", "speech_to_text"), "ASR"),
    (
        ("sts", "speech_to_speech", "deepfilter", "mossformer", "voice_conversion"),
        "STS",
    ),
)

# Video diffusion: config model_type is the TASK (ti2v / t2v / i2v), not an engine name.
VIDEO_TYPE_KEYWORDS: tuple[str, ...] = ("video", "text_to_video", "image_to_video")
VIDEO_TYPES: tuple[str, ...] = ("ti2v", "t2v", "i2v", "wan", "ltx", "ltxv")
VIDEO_NAME_HINTS: tuple[str, ...] = ("wan2.", "-wan-", "ltx-video", "ltxvideo")

# Directory-name rules (lower-cased name), first match wins. A checkpoint with no config.json:
NAME_RULES_NO_CONFIG: tuple[tuple[tuple[str, ...], str], ...] = (
    # a bare VAE or a depth estimator generates no image on its own
    (("vae", "depth_anything", "depth-anything", "da3nested"), "ENCODER"),
    (("depth",), "IMAGE_GEN"),
    (("tts", "voice"), "TTS"),
    (("asr", "whisper"), "ASR"),
    (("vision", "vlm", "omni"), "VLM"),
    (IMAGE_NAME_HINTS, "IMAGE_GEN"),
    (("wan", "ltx", "video"), "VIDEO"),
)
# ... and a config whose model_type neither mlx-lm nor mlx-vlm knows:
NAME_RULES_UNSUPPORTED: tuple[tuple[tuple[str, ...], str], ...] = (
    # a bare VAE or a depth estimator generates no image on its own
    (("vae", "depth_anything", "depth-anything", "da3nested"), "ENCODER"),
    (("depth",), "IMAGE_GEN"),
    (("tts", "voice"), "TTS"),
    (("asr", "whisper"), "ASR"),
    (("ocr",), "OCR"),
    (("sts", "speech_to_speech"), "STS"),
    (("video", "text_to_video", "image_to_video", "wan2.", "ltx"), "VIDEO"),
)

# Text retrieval checkpoints (Qwen3-Embedding / -Reranker) load through the LLM engine and serve pooled vectors / scores;
# only the repo name says so. Order matters: "reranker" wins over "embedding".
RETRIEVAL_NAME_HINTS: tuple[tuple[str, str], ...] = (
    ("reranker", "reranker"),
    ("embedding", "embedding"),
)


TABLE: dict[str, Any] = {
    "MODEL_TYPE_REMAP": MODEL_TYPE_REMAP,
    "VISION_TYPES": VISION_TYPES,
    "VISION_ARCH_KEYWORDS": VISION_ARCH_KEYWORDS,
    "DIFFUSION_TYPES": DIFFUSION_TYPES,
    "IMAGE_NAME_HINTS": IMAGE_NAME_HINTS,
    "EMBEDDING_ENGINES": EMBEDDING_ENGINES,
    "DIFFUSION_ARCH_KEYWORDS": DIFFUSION_ARCH_KEYWORDS,
    "ASR_TYPES": ASR_TYPES,
    "TTS_TYPES": TTS_TYPES,
    "TYPE_KEYWORD_RULES": TYPE_KEYWORD_RULES,
    "VIDEO_TYPE_KEYWORDS": VIDEO_TYPE_KEYWORDS,
    "VIDEO_TYPES": VIDEO_TYPES,
    "VIDEO_NAME_HINTS": VIDEO_NAME_HINTS,
    "NAME_RULES_NO_CONFIG": NAME_RULES_NO_CONFIG,
    "NAME_RULES_UNSUPPORTED": NAME_RULES_UNSUPPORTED,
    "RETRIEVAL_NAME_HINTS": RETRIEVAL_NAME_HINTS,
}


# ModelType.name -> the kind a model card reports (/v1/models, OpenRouter / Ollama / Anthropic views)
CARD_KIND_FOR_TYPE: dict[str, str] = {
    "LLM": "chat",
    "VLM": "vlm",
    "TTS": "tts",
    "ASR": "asr",
    "IMAGE_GEN": "image",
    "OCR": "ocr",
    "STS": "sts",
    "VIDEO": "video",
    "EMBEDDING": "embedding",
    "RERANKER": "reranker",
    "CLASSIFIER": "classifier",
    "DECISION": "decision",
    # not servable on their own: a client that offers chat models must not offer these
    "DRAFTER": "drafter",
    "ENCODER": "encoder",
}

# ModelType.name -> the directory-scan label (model_discovery); a type with no row is "llm"
DISCOVERY_KIND_FOR_TYPE: dict[str, str] = {
    "LLM": "llm",
    "VLM": "vlm",
    "TTS": "audio_tts",
    "ASR": "audio_stt",
    "IMAGE_GEN": "image_gen",
    "OCR": "ocr",
    "STS": "sts",
    "VIDEO": "video",
}


_LIVE_REMAP: dict[str, str] | None = None


def live_remap() -> dict[str, str]:
    """The remap tables of the installed libraries (mlx-vlm over mlx-lm over the copy above): a checkpoint whose type mlx-vlm
    itself renames (``cohere2_vision`` -> ``aya_vision``) must be classified under the name that has a model package."""
    global _LIVE_REMAP
    if _LIVE_REMAP is None:
        merged = dict(MODEL_TYPE_REMAP)
        from yunshu_engine.arch.qwen4.family import QWEN4_MODULE_OF_TYPE

        # the official Qwen4 release runs on the preview's package
        merged.update(QWEN4_MODULE_OF_TYPE)
        for module in ("mlx_lm.utils", "mlx_vlm.utils"):
            try:
                table = getattr(
                    __import__(module, fromlist=["MODEL_REMAPPING"]),
                    "MODEL_REMAPPING",
                    None,
                )
            except Exception:  # noqa: BLE001 - a library that cannot import leaves the copy
                continue
            if isinstance(table, dict):
                merged.update({str(k): str(v) for k, v in table.items()})
        _LIVE_REMAP = merged
    return _LIVE_REMAP


def remap(model_type: str) -> str:
    """The name mlx-lm / mlx-vlm import for ``model_type`` (itself when it is not remapped)."""
    return live_remap().get(model_type, model_type)


def is_vision_type(remapped: str) -> bool:
    return remapped in VISION_TYPES


def is_vision_arch(arch: str) -> bool:
    return any(k in arch.lower() for k in VISION_ARCH_KEYWORDS)


def is_diffusion_type(model_type: str) -> bool:
    return model_type in DIFFUSION_TYPES


def is_image_name(name_lower: str) -> bool:
    return any(k in name_lower for k in IMAGE_NAME_HINTS)


def is_assistant_vlm(model_type: str) -> bool:
    return (
        model_type.startswith(ASSISTANT_VLM_PREFIX)
        and ASSISTANT_VLM_MARKER in model_type
    )


def embedding_engine(model_type: Any) -> tuple[str, str] | None:
    """(module, class) of the embedding engine for ``model_type``, or None (non-str values never match)."""
    if isinstance(model_type, str):
        return EMBEDDING_ENGINES.get(model_type)
    return None


def is_embedding(model_type: Any) -> bool:
    return embedding_engine(model_type) is not None


def kind_from_name(
    name_lower: str, rules: tuple[tuple[tuple[str, ...], str], ...]
) -> str | None:
    """The first rule whose keyword occurs in the lower-cased directory name."""
    for keywords, kind in rules:
        if any(k in name_lower for k in keywords):
            return kind
    return None


def kind_from_architectures(architectures: Any) -> str | None:
    """Diffusion / depth pipelines by architecture class name (checked before the speech rules)."""
    for arch in architectures:
        if any(k in arch for k in DIFFUSION_ARCH_KEYWORDS):
            return "IMAGE_GEN"
    return None


def speech_kind_from_architectures(architectures: Any) -> str | None:
    """TTS / ASR by architecture-name keywords ("speech" + "text" forms, or a bare "tts")."""
    for arch in architectures:
        arch_lower = arch.lower()
        if "speech" in arch_lower and "text" in arch_lower:
            if "tts" in arch_lower or "synthes" in arch_lower:
                return "TTS"
            if (
                "asr" in arch_lower
                or "recogni" in arch_lower
                or "whisper" in arch_lower
            ):
                return "ASR"
        if "tts" in arch_lower:
            return "TTS"
    return None


_AUDIO_KINDS = {"tts": "TTS", "stt": "ASR", "sts": "STS"}


def chat_library_loads(model_type: str) -> bool:
    """True when mlx-lm or mlx-vlm has a model class for ``model_type`` (read from their directories, nothing is
    imported)."""
    name = remap(model_type)
    for library in ("mlx_vlm", "mlx_lm"):
        spec = importlib.util.find_spec(library)
        if spec is None or not spec.origin:
            continue
        models = Path(spec.origin).parent / "models"
        if (models / name).is_dir() or (models / f"{name}.py").is_file():
            return True
    return False


def audio_library_kind(model_type: str) -> str | None:
    """What the installed mlx-audio serves ``model_type`` as (its registry is import-free), so a new family needs no
    list here. None for a type the chat libraries load (the config's architectures decide those: glm, mimo,
    lfm3_audio), and for codecs, VAD and the other helper kinds."""
    if not model_type or chat_library_loads(model_type):
        return None
    try:
        from mlx_audio.registry import classify_model
    except ImportError:
        return None
    return _AUDIO_KINDS.get(classify_model(model_type))


def kind_from_model_type(model_type: str) -> str | None:
    """Speech / video kind from the (normalised) config model_type: exact names, mlx-audio's registry, then keyword
    rules, then video."""
    if model_type in ASR_TYPES:
        return "ASR"
    if model_type in TTS_TYPES:
        return "TTS"
    if (kind := audio_library_kind(model_type)) is not None:
        return kind
    for keywords, kind in TYPE_KEYWORD_RULES:
        if any(k in model_type for k in keywords):
            return kind
    if any(k in model_type for k in VIDEO_TYPE_KEYWORDS) or model_type in VIDEO_TYPES:
        return "VIDEO"
    return None


def audio_kind_from_config(
    model_type: str, config: dict, name_lower: str
) -> str | None:
    """Speech checkpoints whose ``model_type`` misleads, read from what mlx-audio itself reads: CSM calls itself
    ``sam`` (a segmenter the chat libraries have), NeMo exports name no type, Orpheus is a llama with an audio
    vocabulary that only its name tells apart."""
    if {"audio_num_codebooks", "audio_vocab_size", "backbone_flavor"} <= set(config):
        return "TTS"
    if {"audio_vae_config", "dit_config", "lm_config"} <= set(config):
        return "TTS"  # VoxCPM 1.5 names no model_type
    if model_type == "fish_omni" and config.get("audio_decoder_config"):
        return "TTS"  # Drama 3 as published; the listen-and-reply model of that type has no audio decoder
    if not model_type and str(config.get("target", "")).startswith(
        "nemo.collections.asr"
    ):
        return "ASR"
    if (
        model_type == "llama"
        and "orpheus" in name_lower.replace("_", "-").split("-")
        and int(config.get("vocab_size") or 0) >= 150_000
    ):
        return "TTS"
    return None


def is_video_name(name_lower: str) -> bool:
    return any(k in name_lower for k in VIDEO_NAME_HINTS)


def is_ocr(model_type: str, name_lower: str, architectures: Any) -> bool:
    return (
        "ocr" in model_type
        or "ocr" in name_lower
        or any("ocr" in arch.lower() for arch in architectures)
    )


def retrieval_kind_from_path(path: str) -> str | None:
    """ "reranker" / "embedding" when the (lower-cased) model path names a retrieval checkpoint."""
    lowered = path.lower()
    for hint, kind in RETRIEVAL_NAME_HINTS:
        if hint in lowered:
            return kind
    return None


def is_omni_config(config: dict) -> bool:
    """A chat model that hears and speaks, or a thinker with an audio tower / an "omni" model_type (some ship no voice)."""
    from . import senses

    has = senses.of(config)
    thinker = config.get("thinker_config")
    return bool(
        ("audio" in has.inputs and has.speaks)
        or (isinstance(thinker, dict) and thinker.get("audio_config"))
        or "omni" in str(config.get("model_type", "")).lower()
    )


def reserved_positions(config: dict) -> int:
    """Rows of the position table that hold no token. RoBERTa counts positions from ``pad_token_id + 1``: bge-m3's 8194
    rows hold 8192 tokens."""
    kind = str(config.get("model_type") or "").replace("-", "_")
    if kind not in ("roberta", "xlm_roberta", "camembert"):
        return 0
    return int(config.get("pad_token_id") or 0) + 1


def diffusion_lm_blocker(model_type: str, model_name: str) -> str | None:
    """The refusal message for a diffusion language model (``model_type`` normalised like ``_detect_model_type``), else None."""
    if model_type not in DIFFUSION_LM_TYPES:
        return None
    return (
        f"'{model_name}' is a diffusion language model (model_type '{model_type}'); diffusion LMs are not "
        "supported yet (Yunshu decodes autoregressively and would emit garbage for it)."
    )


def image_layout_blocker(model_path: Any) -> str | None:
    """The refusal message when an image checkpoint is not in the Z-Image pipeline layout (a ``transformer/``
    subdirectory next to ``text_encoder/`` and ``vae/``; Lance / Wan ship flat), else None."""
    from pathlib import Path

    p = Path(model_path)
    from yunshu_engine.arch.formats.picture_families import family_for_path

    declared = family_for_path(p)
    if declared is not None and declared.operation == "upscale":
        return None  # SeedVR2's original checkpoint has flat transformer and VAE files.
    if (p / "transformer").is_dir():
        return None
    return (
        f"Image model '{p.name}' has a flat layout (no transformer/ subdirectory, e.g. a Lance / Wan "
        "checkpoint); the image engine loads only the Z-Image pipeline layout (transformer/, text_encoder/, "
        "vae/), so it cannot be served yet."
    )


# Aliases accepted by mlx-vlm encoder loading.
ENCODER_MODEL_REMAP = {"roberta": "xlm_roberta", "xlm-roberta": "xlm_roberta"}
