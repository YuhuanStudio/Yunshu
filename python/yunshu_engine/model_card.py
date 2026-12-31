"""ModelCard: one description of a served model, derived from the checkpoint on disk.

Every field comes from the checkpoint files (``config.json``, the chat template,
``generation_config.json``, safetensors headers, ``model_index.json``, the speech
configs) or from the engine's own routing tables (``spec_select`` for speculative
decoding, the request models for supported parameters). Nothing is guessed from the
model name except where the engine itself does the same (embedding / reranker dirs,
see ``model_manager._detect_model_type``).

The gateway renders the card in several wire formats (OpenAI / Anthropic ``/v1/models``,
OpenRouter, vLLM, LM Studio, Ollama ``/api/show``); see ``yunshu_gateway/model_card_formats.py``.
This module has no MLX import and is cheap to call.
"""

from __future__ import annotations

import html
import json
import logging
import math
import re
import struct
import threading
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from . import model_origin
from .arch.formats import engine_kind, senses
from .media_facts import request_parameters

logger = logging.getLogger(__name__)

# The model's output limit (Qwen3.8 card Best Practices: 262,144 thinking / 131,072 answer);
# also the cap applied when a request omits max_tokens (yunshu_engine.output_limits).
from .output_limits import MODEL_MAX_OUTPUT_TOKENS as API_MAX_OUTPUT_TOKENS
from .voice_catalog import voices_of

# Sampling / control parameters accepted by the chat routes (names are ChatRequest fields;
# OpenRouter's ``supported_parameters`` uses the same vocabulary).
TEXT_PARAMETERS = [
    "max_tokens",
    "max_completion_tokens",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "top_n_sigma",
    "repetition_penalty",
    "frequency_penalty",
    "presence_penalty",
    "xtc_probability",
    "xtc_threshold",
    "typical_p",
    "mirostat",
    "mirostat_tau",
    "mirostat_eta",
    "dry_multiplier",
    "dry_base",
    "dry_allowed_length",
    "dry_sequence_breakers",
    "logit_bias",
    "seed",
    "stop",
    "n",
    "stream",
    "logprobs",
    "top_logprobs",
    "prompt_logprobs",
    "min_tokens",
    "ignore_eos",
    "suppress_tokens",
    "stop_token_ids",
    "spec_decode",
    "timeout",
    "response_format",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "reasoning_effort",
    "enable_thinking",
    "thinking_budget",
    "chat_template_kwargs",
    "guided_regex",
    "guided_choice",
    "guided_grammar",
    "guided_json",
]
# OpenRouter-only spellings of the same features.
OPENROUTER_ALIASES = {
    "response_format": ["structured_outputs"],
    "reasoning_effort": ["reasoning", "include_reasoning"],
}

_ENDPOINTS: dict[str, list[str]] = {
    "chat": [
        "/v1/chat/completions",
        "/v1/responses",
        "/v1/messages",
        "/v1/messages/count_tokens",
        "/v1/completions",
        "/v1/embeddings",
        "/v1/tokenize",
        "/v1/detokenize",
    ],
    "embedding": ["/v1/embeddings", "/pooling"],
    "reranker": ["/rerank", "/score"],
    "classifier": ["/v1/classify"],
    "decision": ["/v1/decisions", "/v1/systemone"],
    "asr": ["/v1/audio/transcriptions"],
    "tts": ["/v1/audio/speech", "/v1/audio/speech/stream", "/v1/audio/voices"],
    "image": ["/v1/images/generations", "/v1/images/edits"],
    "ocr": ["/v1/ocr"],
    "video": [],
    "sts": [],
}
_ENDPOINTS["vlm"] = _ENDPOINTS["chat"]
# the speech route follows from what the model answers with, not from its kind (_derive)
_ENDPOINTS["omni"] = _ENDPOINTS["chat"]

_API_FORMATS = {
    "/v1/chat/completions": "chat_completions",
    "/v1/responses": "responses",
    "/v1/messages": "messages",
    "/v1/completions": "completions",
}


# ── file helpers ─────────────────────────────────────────────────────────────


def _read_json(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _read_text(path: Path, limit: int = 4_000_000) -> str:
    try:
        return path.read_text()[:limit]
    except (OSError, UnicodeDecodeError):
        return ""


def _text_config(config: dict) -> dict:
    """The language-model sub-config (Qwen3.5 / GLM-OCR / omni nest it)."""
    for key in ("text_config", "language_config"):
        if isinstance(config.get(key), dict):
            return config[key]
    thinker = config.get("thinker_config")
    if isinstance(thinker, dict) and isinstance(thinker.get("text_config"), dict):
        return thinker["text_config"]
    return config


def chat_template_text(model_path: Path) -> str:
    """The chat template as the tokenizer would load it (file, then tokenizer_config). An empty template counts as
    none, as it does in the tokenizer and in the engine's encoder install."""
    for name in ("chat_template.jinja", "chat_template.json"):
        text = _read_text(model_path / name)
        if text and name.endswith(".jinja"):
            return text
        if text:
            try:
                data = json.loads(text)
            except ValueError:
                continue
            tpl = _template_value(
                data.get("chat_template") if isinstance(data, dict) else None
            )
            if tpl:
                return tpl
    tk = _read_json(model_path / "tokenizer_config.json") or {}
    tpl = _template_value(tk.get("chat_template"))
    if tpl:
        return tpl
    # no shipped template: the family's own encoder declares the template the card may claim (CARD_TEMPLATE)
    enc = registry_chat_encoder(
        (_read_json(model_path / "config.json") or {}).get("model_type")
    )
    return getattr(enc, "CARD_TEMPLATE", "") if enc is not None else ""


def _template_value(tpl: object) -> str:
    if isinstance(tpl, str):
        return tpl
    if isinstance(tpl, list):
        return "\n".join(str(t.get("template", "")) for t in tpl if isinstance(t, dict))
    return ""


from .arch.registry import chat_encoder as registry_chat_encoder  # noqa: E402

# ── template introspection ───────────────────────────────────────────────────

_EFFORT_TUPLE = re.compile(r"reasoning_effort\s+not\s+in\s+\(([^)]*)\)")
_EFFORT_MAP = re.compile(r"effort_map\s*=\s*\{([^}]*)\}")
_EFFORT_SET = re.compile(r"set\s+reasoning_effort\s*=\s*['\"]([\w-]+)['\"]")
_EFFORT_DEFAULT = re.compile(r"reasoning_effort\s*\|\s*default\(\s*['\"]([\w-]+)['\"]")


def reasoning_levels(template: str) -> tuple[list[str], str | None]:
    """Reasoning-effort levels the chat template accepts, and its default.

    Qwen3.8 validates ``reasoning_effort not in ('xhigh', 'medium', 'low')`` and defaults
    to ``xhigh``; both are read straight from the template.
    """
    m = _EFFORT_TUPLE.search(template)
    levels = re.findall(r"['\"]([\w-]+)['\"]", m.group(1)) if m else []
    if not levels and (m := _EFFORT_MAP.search(template)):
        # Inkling: a table of names; "none" and "minimal" are thinking switched off (output_limits.fold_effort)
        names = re.findall(r"['\"]([\w-]+)['\"]\s*:", m.group(1))
        levels = [x for x in names if x not in ("none", "minimal")]
    if not levels and "<|channel|>analysis" in template:
        levels = [
            "low",
            "medium",
            "high",
        ]  # gpt-oss takes the word as it is; its card names these
    d = _EFFORT_DEFAULT.search(template) or _EFFORT_SET.search(template)
    return levels, (d.group(1) if d else None)


# OpenAI's ladder mapped onto the template's own levels.  "none" / "minimal" are not rungs: the
# request layer turns them into thinking disabled (output_limits.fold_effort).
_EFFORT_ALIASES = {
    "high": ("xhigh", "high", "medium"),
    "max": ("xhigh", "high"),
}


def normalize_effort(effort: str, levels: list[str]) -> str:
    """Map an OpenAI-style ``reasoning_effort`` onto a level the template accepts.

    The Qwen3.8 template raises on anything outside ``levels`` (OpenAI clients send
    ``high``, which it does not know), so ``high`` becomes its ``xhigh``.
    """
    e = str(effort).strip().lower()
    if not levels or e in levels:
        return e
    for cand in _EFFORT_ALIASES.get(e, ()):
        if cand in levels:
            return cand
    return e


# How a template reads an absent ``enable_thinking``: each spelling decides what the default is.
_ON_BY_DEFAULT = (
    # Qwen3.8: unless disabled
    r"enable_thinking\s+is\s+undefined\s+or\s+enable_thinking\s+is\s+true",
    # Qwen3.5-9B: closed only when asked
    r"enable_thinking\s+is\s+defined\s+and\s+enable_thinking\s+is\s+false",
)


def thinking_default_on(template: str) -> bool:
    """Whether the template thinks when the request does not say (``enable_thinking`` undefined).

    The template itself answers: it is rendered with the switch unset, on and off, and the unset
    rendering is one of the other two, however the condition is spelled. Where it cannot be rendered
    with a plain message, or the switch changes nothing there, the known spellings are read."""
    rendered = _render_switch(template)
    if rendered is not None and rendered[True] != rendered[False]:
        return bool(rendered[None] == rendered[True])
    return any(re.search(p, template) for p in _ON_BY_DEFAULT)


@lru_cache(maxsize=32)
def _render_switch(template: str) -> dict | None:
    """The template's prompt for one user turn with ``enable_thinking`` unset, True and False."""
    try:
        from transformers.utils.chat_template_utils import render_jinja_template

        out = {}
        for value in (None, True, False):
            switch: dict[str, Any] = {} if value is None else {"enable_thinking": value}
            out[value] = render_jinja_template(
                conversations=[[{"role": "user", "content": "x"}]],
                chat_template=template,
                add_generation_prompt=True,
                **switch,
            )[0][0]
        return out
    except Exception:  # noqa: BLE001 - a template may need more than a plain turn
        return None


def _reasoning(template: str, text_cfg: dict, config: dict) -> dict:
    thinks = "<think>" in template or "enable_thinking" in template
    levels, default = reasoning_levels(template)
    toggle = "enable_thinking" in template
    default_on = None
    if toggle:
        default_on = thinking_default_on(template)
    elif thinks and re.search(
        r"add_generation_prompt\s*-?%\}.{0,200}?['\"]<think>['\"]", template, re.S
    ):
        # no toggle: the generation prompt itself opens the thinking (GLM), so it is always on
        default_on = True
    if not thinks and not levels:
        return {"supported": False}
    out: dict[str, Any] = {
        "supported": True,
        "toggle": "enable_thinking" if toggle else None,
        "default_enabled": default_on,
        "effort_levels": levels,
        "default_effort": default,
        "effort_field": "reasoning_effort" if levels else None,
        "budget_field": "thinking_budget",
        "output_field": "reasoning_content",
    }
    if levels:
        out["effort_aliases"] = {
            a: normalize_effort(a, levels)
            for a in ("minimal", "high")
            if normalize_effort(a, levels) in levels
        }
    return out


# ── safetensors headers → parameter count ────────────────────────────────────

_DTYPE_BITS = {
    "F64": 64,
    "F32": 32,
    "F16": 16,
    "BF16": 16,
    "I64": 64,
    "I32": 32,
    "U32": 32,
    "I16": 16,
    "U16": 16,
    "I8": 8,
    "U8": 8,
    "F8_E4M3": 8,
    "F8_E5M2": 8,
    "BOOL": 8,
}


def _safetensors_header(path: Path) -> dict:
    """The header dict of a safetensors file. A header whose declared length runs past the end
    of the file (truncated or corrupt) or that is not a dict is unreadable: ValueError — the
    caller skips the shard, and a huge declared length never triggers a huge read (the guard
    class of omlx 52252850)."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        if n > 200_000_000:
            raise ValueError("implausible safetensors header")
        f.seek(0, 2)
        if 8 + n > f.tell():
            raise ValueError("safetensors header runs past the end of the file")
        f.seek(8)
        header = json.loads(f.read(n))
    if not isinstance(header, dict):
        raise ValueError("safetensors header is not a dict")
    return header


def count_parameters(model_path: Path, quant: dict | None) -> tuple[int | None, int]:
    """(parameter count without lookup tables, weight bytes) from the safetensors headers. ``quant``: the config's block.

    Quantized linears store ``uint32`` words that hold ``32/bits`` weights each and a
    ``.scales`` / ``.biases`` pair; the count uses the layer's own bit width and skips the
    scale tensors, so a 4-bit 27B checkpoint reports ~27B, not ~3.5B.
    """
    files = sorted(model_path.glob("model*.safetensors"))
    if not files:
        files = sorted(
            p for p in model_path.glob("*.safetensors") if "mtp" not in p.name
        )
    if not files:
        files = sorted(model_path.rglob("*.safetensors"))
    if not files:
        # whisper's npz names its arrays; gguf / bin weights: size only, no tensor headers to read
        others = [
            f for ext in ("*.npz", "*.gguf", "*.bin") for f in model_path.glob(ext)
        ]
        size = sum(f.stat().st_size for f in others)
        arrays = [
            math.prod(a["shape"])
            for f in others
            if f.suffix == ".npz"
            for a in model_origin.npz_header(f).values()
        ]
        return sum(arrays) or None, size
    total_bytes = sum(f.stat().st_size for f in files)
    params = 0
    for f in files:
        try:
            header = _safetensors_header(f)
            file_params = 0
            for name, meta in header.items():
                if name == "__metadata__" or not isinstance(meta, dict):
                    continue
                if name.endswith((".scales", ".biases")) and (
                    name.rsplit(".", 1)[0] + ".weight" in header
                ):
                    continue
                if model_origin.is_lookup(name):
                    continue
                n = 1
                for d in meta.get("shape", []):
                    n *= int(d)
                if bits := model_origin.width_of(name, header, quant):
                    n = n * 32 // bits
                file_params += n
            params += file_params
        except (OSError, ValueError, KeyError, struct.error):
            # an unreadable or inconsistent shard contributes nothing and the count continues
            # with the rest (omlx 52252850: one bad file no longer kills the model list)
            continue
    return params, total_bytes


def weight_headers(model_path: Path) -> list[dict]:
    """Every readable weight header below the checkpoint."""
    out = []
    for f in sorted(model_path.rglob("*.safetensors")):
        try:
            out.append(_safetensors_header(f))
        except (OSError, ValueError, struct.error):
            continue
    return out or [model_origin.npz_header(f) for f in model_path.glob("*.npz")]


def quantization_info(config: dict, model_path: Path | None = None) -> dict | None:
    """Bits per layer group from ``quantization`` / ``quantization_config``, or a component-level
    ``quantize_config.json`` (diffusion checkpoints)."""
    q = config.get("quantization") or config.get("quantization_config")
    if not isinstance(q, dict) and model_path is not None:
        qc = _read_json(model_path / "quantize_config.json")
        q = qc.get("quantization") if qc else None
        if isinstance(q, dict):
            return {
                "bits": q.get("bits"),
                "group_size": q.get("group_size"),
                "mode": q.get("mode", "affine"),
                "layer_groups": {},
                "skip_components": q.get("skip_components", []),
            }
    if not isinstance(q, dict) or not q.get("bits"):
        return None
    groups: dict[str, int] = {}
    for v in q.values():
        if isinstance(v, dict) and v.get("bits"):
            groups[str(v["bits"])] = groups.get(str(v["bits"]), 0) + 1
    return {
        "bits": q.get("bits"),
        "group_size": q.get("group_size"),
        "mode": q.get("mode", "affine"),
        # {bits: number of layers overriding the default}: mixed-precision checkpoints
        # (oQ) keep sensitive projections at higher bits.
        "layer_groups": groups,
    }


# ── the card ─────────────────────────────────────────────────────────────────


@dataclass
class ModelCard:
    id: str
    display_name: str
    # chat | vlm | omni | embedding | reranker | asr | tts | sts | image | ocr | video
    kind: str
    family: str | None = None  # config model_type (text model_type for nested configs)
    # "Google" (model_identity: config model_type table, catalog override)
    developer: str | None = None
    developer_hf_owner: str | None = None
    family_name: str | None = None  # "Gemma"
    architecture: str | None = None
    parameters: int | None = None
    quantization: dict | None = None
    # The float type of the weights that are not packed ("bf16"); for an unquantized checkpoint, its precision.
    dtype: str | None = None
    # {"license", "license_name", "license_link", "license_file", "base_model": [...], "languages": [...]} (model_origin)
    origin: dict = field(default_factory=dict)
    input_modalities: list[str] = field(default_factory=list)
    output_modalities: list[str] = field(default_factory=list)
    # What the checkpoint itself can do, served here or not: {"input": [...], "output": [...], "full_duplex": bool,
    # "not_served": ["audio output", "full duplex"]}. None for a model that is not a multimodal chat model.
    checkpoint_modalities: dict | None = None
    context: dict = field(default_factory=dict)
    max_output_tokens: int | None = None
    reasoning: dict = field(default_factory=lambda: {"supported": False})
    tools: dict = field(default_factory=dict)
    structured_output: dict = field(default_factory=dict)
    logprobs: dict = field(default_factory=dict)
    embeddings: dict | None = None
    audio: dict | None = None
    image: dict | None = None
    #: what the route of a picture, speech, recognition or embedding model takes (media_facts)
    request_parameters: dict = field(default_factory=dict)
    speculative: dict = field(default_factory=lambda: {"available": False})
    prefix_cache: dict = field(default_factory=lambda: {"supported": False})
    # Where the model sits in frontend/docs/guides/model-support.mdx: {"tier": key, "label": text}.
    support: dict = field(default_factory=dict)
    # Runtime facts of a loaded engine: {"layer", "drafter": {"in_use", "kind"}, "expert_streaming": {...}}; {} unloaded.
    serving: dict = field(default_factory=dict)
    state: dict = field(default_factory=dict)
    memory: dict = field(default_factory=dict)
    api: dict = field(default_factory=dict)
    contract: dict = field(default_factory=dict)
    supported_parameters: list[str] = field(default_factory=list)
    generation_defaults: dict = field(default_factory=dict)
    # Effective sampling defaults for a request that omits them: {param: {value, source}}.
    sampling_defaults: dict = field(default_factory=dict)
    created: int = 0
    # First prose paragraph of the checkpoint's README (plain text, capped); None when it has none.
    description: str | None = None
    path: str | None = None

    def to_dict(self) -> dict:
        from dataclasses import asdict

        return asdict(self)

    def capabilities(self) -> list[str]:
        """Flat capability tags shared by LM Studio / vLLM / Ollama style clients."""
        caps: list[str] = []
        if self.kind in ("chat", "vlm", "omni"):
            caps += ["completion", "chat"]
        if self.tools.get("supported"):
            caps += ["tools", "tool_use", "function_calling"]
        if "image" in self.input_modalities and self.kind in ("chat", "vlm", "omni"):
            caps += ["vision"]
        if "audio" in self.input_modalities and self.kind in ("chat", "vlm", "omni"):
            caps += ["audio"]
        if self.reasoning.get("supported"):
            caps += ["thinking", "reasoning"]
        if self.structured_output.get("json_schema"):
            caps += ["structured_output"]
        if self.kind == "embedding":
            caps += ["embedding"]
        if self.kind == "reranker":
            caps += ["rerank", "score"]
            if (self.architecture or "").endswith("ForSequenceClassification"):
                caps += ["classify"]
        if self.kind == "classifier":
            caps += ["classify"]
        if self.kind == "decision":
            caps += ["decision"]
        if self.kind == "asr":
            caps += ["transcription"]
        if self.kind == "tts":
            caps += ["speech"]
        if self.kind == "image":
            caps += ["image_generation"]
        if self.kind == "ocr":
            caps += ["ocr"]
        return list(dict.fromkeys(caps))


def _kind_for(model_path: Path, config: dict, model_type_name: str | None) -> str:
    if model_type_name is None:
        try:
            from .model_discovery import model_type_of

            model_type_name = model_type_of(model_path).name
        except Exception:
            model_type_name = "LLM"
    kind = engine_kind.CARD_KIND_FOR_TYPE.get(model_type_name, "chat")
    if engine_kind.is_assistant_vlm(str(config.get("model_type") or "")):
        kind = "drafter"  # loaded beside its target model by spec decode, never chatted with
    if (
        kind == "classifier"
        and config.get("num_labels", len(config.get("id2label", {})) or 2) == 1
    ):
        kind = "reranker"
    # Text retrieval models (Qwen3-Embedding / -Reranker) load through the LLM engine and
    # serve pooled vectors / scores; the engine's detector already keys the VL variants off
    # the name, so the card does the same for the text ones.
    if kind in ("chat", "vlm"):
        kind = engine_kind.retrieval_kind_from_path(str(model_path)) or kind
    if kind in ("chat", "vlm") and engine_kind.is_omni_config(config):
        kind = "omni"
    if kind == "vlm" and not (senses.sees(config) or senses.hears(config)):
        # served by the VLM engine, but the checkpoint has no vision tower: no image input to claim
        kind = "chat"
    # loose weights (a LoRA, a ControlNet, a half of a converted model) are a part: nothing chats with them
    if kind in ("chat", "vlm") and not config and any(model_path.glob("*.safetensors")):
        kind = "encoder"
    return kind


def _senses(kind: str, model_path: Path, config: dict) -> senses.Senses | None:
    """What a chat checkpoint holds and what of it is served; None for the other kinds, whose shape is their kind's."""
    if kind not in ("vlm", "omni"):
        return None
    return senses.of(
        config,
        clip_processor=(model_path / "video_preprocessor_config.json").exists(),
    )


def _modalities(
    kind: str, model_path: Path, config: dict
) -> tuple[list[str], list[str]]:
    """What a request may send to this model here, and what it can get back."""
    has = _senses(kind, model_path, config)
    if has is not None:
        return list(has.served_inputs), list(has.served_outputs)
    if kind == "chat":
        return ["text"], ["text"]
    if kind == "encoder" and senses.turn_detector(config, model_path):
        return ["audio"], []  # the call's sound, inside a realtime session
    if kind in ("drafter", "encoder"):
        return [], []  # a part of another model: nobody sends it anything
    if kind in ("embedding", "reranker"):
        ins = ["text"] + (["image"] if "vision_config" in config else [])
        if engine_kind.is_embedding(str(config.get("model_type") or "")):
            # EmbeddingGemma 2 puts sound and clips into the same space (gemma_embedding_engine)
            ins = list(senses.of(config).inputs)
        return ins, ["embedding"] if kind == "embedding" else ["score"]
    if kind == "classifier":
        return ["text"], ["classification"]
    if kind == "decision":
        return ["text", "image"] if "vision_config" in config else ["text"], [
            "decision"
        ]
    if kind == "asr":
        return ["audio"], ["text"]
    if kind == "tts":
        return ["text"], ["audio"]
    if kind == "sts":
        return ["audio"], ["audio"]
    if kind == "image":
        return ["text", "image"], ["image"]
    if kind == "ocr":
        return ["image"], ["text"]
    if kind == "video":
        return ["text", "image"], ["video"]
    return ["text"], ["text"]


def _context(kind: str, config: dict, text_cfg: dict) -> dict:
    if kind == "asr" and "n_text_ctx" in config:
        return {
            "length": config["n_text_ctx"],
            "native": config["n_text_ctx"],
            "source": "n_text_ctx",
        }
    if kind not in (
        "chat",
        "vlm",
        "omni",
        "embedding",
        "reranker",
        "classifier",
        "ocr",
        "decision",
    ):
        return {}
    from . import context_limit

    hit = context_limit.from_config(config)
    length, source = hit if hit else (None, None)
    rope = text_cfg.get("rope_scaling") or text_cfg.get("rope_parameters") or {}
    native = length
    if isinstance(rope, dict):
        orig = rope.get("original_max_position_embeddings")
        if isinstance(orig, int) and orig:
            native = orig
        factor = rope.get("factor")
        if (
            isinstance(factor, (int, float))
            and factor > 1
            and native == length
            and length
        ):
            # rope-scaled config that only lists the native window
            length = (
                int(length * factor)
                if rope.get("type") in ("yarn", "linear")
                else length
            )
    if length is None:
        return {}
    return {
        "length": length,
        "native": native,
        # The engine applies no tighter cap than the checkpoint's window; memory is the
        # practical limit (see /debug/memory-guard), not a hard-coded ceiling.
        "effective": length,
        "source": source,
        "rope_scaling": rope
        if isinstance(rope, dict) and rope.get("type") not in (None, "default")
        else None,
    }


def _speculative(kind: str, model_path: Path, config: dict) -> dict:
    if kind not in ("chat", "vlm", "omni"):
        return {"available": False}
    try:
        from . import spec_select
        from .arch import registry
        from .mtp_checkpoint import is_mtp_capable

        text = config.get("text_config")
        family = registry.is_spec_model_type(config.get("model_type")) or (
            isinstance(text, dict)
            and registry.is_spec_model_type(text.get("model_type"))
        )
        mtp = family and is_mtp_capable(str(model_path))
        choice = spec_select.choose(config, spec_family=family, mtp_capable=mtp)
    except Exception:
        logger.debug("speculative probe failed", exc_info=True)
        return {"available": False}
    from . import settings

    return {
        "available": choice.kind != "none",
        "method": {"dflash": "dflash2", "mtp": "mtp"}.get(choice.kind),
        "mtp_head": bool(mtp),
        "drafter": choice.drafter,
        "block_size": settings.get("YUNSHU_MTP_BLOCK_SIZE")
        or (6 if choice.kind == "mtp" else None),
        "lossless": True
        if choice.kind != "none"
        else None,  # batch-invariant verify: spec on == off
        "reason": choice.reason,
    }


def _known_architecture(config: dict) -> bool:
    """Whether this installation has a model class for a chat checkpoint: an arch of ours, or a module of mlx-vlm / mlx-lm.
    Looks at files only: a card is built without importing MLX."""
    from importlib.util import find_spec

    from .arch import registry

    name = str(config.get("model_type") or "").lower().replace("-", "_")
    if not name or registry.resolve(name) is not None:
        return True
    module = engine_kind.remap(name)
    for package in ("mlx_vlm", "mlx_lm"):
        spec = find_spec(package)
        for root in (spec.submodule_search_locations or ()) if spec else ():
            models = Path(root) / "models"
            if (models / f"{module}.py").exists() or (models / module).is_dir():
                return True
    return False


def _support(kind: str, model_path: Path, config: dict) -> dict:
    """The support tier of a checkpoint: from the family its architecture declares (arch ``FAMILY``), never from its file name."""
    if kind == "decision":
        return {"tier": "decisions", "label": "Decisions (joint schema head)"}
    if kind not in ("chat", "vlm", "omni"):
        return {"tier": "other_modality", "label": "Other modality"}
    if not _known_architecture(config):
        return {
            "tier": "not_supported",
            "label": f"This version of Yunshu cannot load the architecture {config.get('model_type')}",
        }
    try:
        from .arch import registry

        family = registry.family(config)
        text = registry.family_text_config(config)
    except Exception:
        family, text = None, {}
    if family is not None and family.is_first_tier(text):
        return {
            "tier": "first_tier",
            "family": family.name,
            "label": "First tier: tuned and measured",
        }
    if family is not None:
        return {
            "tier": "tuned_family",
            "family": family.name,
            "label": f"Tuned {family.name} family",
        }
    if kind == "chat":
        return {"tier": "generic_text", "label": "Generic text (mlx-lm)"}
    return {"tier": "generic_vision", "label": "Generic vision-language (mlx-vlm)"}


def _serving(engine: Any) -> dict:
    """What a loaded engine really runs: the round-driver layer, whether a drafter is attached (the runner's
    ``draft_kind`` alone names a default even with none), and the expert-streaming share when the experts stream."""
    runner = getattr(engine, "_batch_runner", None)
    layer = getattr(
        getattr(getattr(runner, "driver", None), "layer", None), "name", None
    )
    drafter = getattr(runner, "drafter", None)
    out: dict = {
        "layer": layer,
        "drafter": {
            "in_use": drafter is not None,
            "kind": getattr(runner, "draft_kind", None)
            if drafter is not None
            else None,
        },
    }
    arenas = getattr(engine, "_estream_arenas", None)
    if arenas:
        total = sum(int(a.num_experts) for a in arenas)
        slots = sum(int(a.slots) for a in arenas)
        out["expert_streaming"] = {
            "active": True,
            "resident_share": round(slots / total, 4) if total else None,
            "resident_experts": sum(len(a.slot_of) for a in arenas),
            "slots": slots,
            "layers": len(arenas),
        }
    else:
        out["expert_streaming"] = {"active": False}
    return out


def _prefix_cache(kind: str, config: dict, text_cfg: dict) -> dict:
    if kind not in ("chat", "vlm", "omni"):
        return {"supported": False}
    layer_types = text_cfg.get("layer_types") or []
    sliding = "sliding_attention" in layer_types or bool(
        text_cfg.get("use_sliding_window") or config.get("use_sliding_window")
    )
    hybrid = "linear_attention" in layer_types
    return {
        "supported": not sliding,
        "kind": "apc",  # every served model, text-only included, uses the APC
        "hybrid_checkpoints": hybrid,
        "media_keyed": kind in ("vlm", "omni"),
        "reason": "sliding-window layers cannot be checkpointed at a prefix boundary"
        if sliding
        else None,
    }


def _audio(kind: str, model_path: Path, config: dict) -> dict | None:
    if kind == "asr":
        langs = config.get("support_languages")
        out: dict[str, Any] = {"task": "transcription"}
        if isinstance(langs, list):
            out["languages"] = langs
        from .stt_steps import card_extras

        out.update(card_extras(config))
        if config.get("model_type") == "whisper":
            n_vocab = int(config.get("n_vocab", 0))
            out["multilingual"] = n_vocab >= 51865
            out["translation"] = out["multilingual"]
            out["audio_context_seconds"] = round(
                int(config.get("n_audio_ctx", 0)) * 2 / 100
            )
            out["mel_bins"] = config.get("n_mels")
        return out
    if kind == "tts":
        talker = config.get("talker_config") or {}
        langs = [k for k in (talker.get("codec_language_id") or {}) if k]
        spk = list((talker.get("spk_id") or {}).keys())
        # a model with voice packs (Kokoro) names them by file
        spk = spk or sorted(
            f.stem for f in (model_path / "voices").glob("*.safetensors")
        )
        details = voices_of(model_path)
        if details is not None and not spk:
            spk = [v["id"] for v in details]
        return {
            "task": "speech_synthesis",
            "tts_model_type": config.get("tts_model_type"),
            "languages": langs,
            "voices": spk,
            **({"voice_details": details} if details else {}),
            "voice_design": config.get("tts_model_type") == "voice_design",
        }
    # a chat model: the voices its spoken answers can be asked for, and whether it hears a video it is sent
    if kind in ("vlm", "omni"):
        from .arch import registry

        chat: dict[str, Any] = {}
        if "audio" in senses.of(config).served_outputs:
            speech = config.get("yunshu_speech") or {}
            talker = config.get("talker_config") or {}
            names = speech.get("voices") or talker.get("speaker_id") or {}
            chat = {
                "task": "spoken_answers",
                "voices": sorted(str(n).lower() for n in names),
            }
            if details := voices_of(model_path):
                chat["voice_details"] = details
        if registry.traits(config.get("model_type")).video_with_sound:
            chat["video_sound"] = True
        return chat or None
    return None


def _image(kind: str, model_path: Path) -> dict | None:
    if kind != "image":
        return None
    idx = _read_json(model_path / "model_index.json") or {}
    return {
        "pipeline": idx.get("_class_name"),
        "components": sorted(k for k in idx if not k.startswith("_")),
    }


def _pooling_mode(model_path: Path) -> str | None:
    """Pooling declared by a sentence-transformers ``1_Pooling/config.json``, when shipped."""
    cfg = _read_json(model_path / "1_Pooling" / "config.json") or {}
    for key, name in (
        ("pooling_mode_lasttoken", "last"),
        ("pooling_mode_mean_tokens", "mean"),
        ("pooling_mode_cls_token", "cls"),
        ("pooling_mode_max_tokens", "max"),
    ):
        if cfg.get(key):
            return name
    return None


def _generation_defaults(model_path: Path) -> dict:
    g = _read_json(model_path / "generation_config.json") or {}
    return {
        k: g[k]
        for k in (
            "temperature",
            "top_p",
            "top_k",
            "repetition_penalty",
            "do_sample",
            "max_new_tokens",
        )
        if k in g
    }


def _effective_sampling(model_path: Path) -> dict:
    from .sampling_defaults import defaults_by_mode

    return defaults_by_mode(model_path)


def _identity(model_id: str, family: str | None, model_path: Path | str | None) -> dict:
    from .model_identity import identity

    return identity(model_id, family, model_path)


def _identity_fields(
    model_id: str, family: str | None, model_path: Path | str | None
) -> dict:
    ident = _identity(model_id, family, model_path)
    return {
        "display_name": ident["display_name"],
        "developer": ident["developer"],
        "developer_hf_owner": ident["developer_hf_owner"],
        "family_name": ident["family_name"],
    }


_STATIC_CACHE: dict[tuple[str, float, str], ModelCard] = {}
_STATIC_LOCK = threading.Lock()


def static_card(
    model_path: str | Path,
    *,
    model_id: str | None = None,
    model_type_name: str | None = None,
) -> ModelCard:
    """Everything read from the checkpoint's files (cached by path + config mtime), with no load state. It reads the
    disk: lists work it out off the event loop and keep it (``model_offer``)."""
    p = Path(model_path)
    mid = model_id or p.name
    try:
        mtime = max(
            (p / n).stat().st_mtime
            for n in ("config.json", "model_index.json")
            if (p / n).exists()
        )
    except (OSError, ValueError):
        mtime = 0.0
    key = (str(p), mtime, model_type_name or "")
    with _STATIC_LOCK:
        base = _STATIC_CACHE.get(key)
    if base is None:
        base = _derive(p, mid, model_type_name)
        with _STATIC_LOCK:
            _STATIC_CACHE[key] = base
    from dataclasses import replace

    # the checkpoint's own config timestamp keeps `created` stable across calls
    return replace(
        base, id=mid, **_identity_fields(mid, base.family, p), created=int(mtime)
    )


def with_state(
    base: ModelCard,
    *,
    loaded: bool = False,
    loading: bool = False,
    pinned: bool = False,
    load_error: str | None = None,
    estimated_bytes: int = 0,
    created: int = 0,
    engine: Any = None,
) -> ModelCard:
    """``base`` with what is true now; reads nothing from disk."""
    from dataclasses import replace

    card = replace(
        base,
        created=created or base.created or int(time.time()),
        # replace() is shallow: runtime facts applied below must not reach the cache
        prefix_cache=dict(base.prefix_cache),
    )
    card.state = {
        "loaded": loaded,
        "loading": loading,
        "pinned": pinned,
        "error": load_error,
        "status": "loaded"
        if loaded
        else "loading"
        if loading
        else "error"
        if load_error
        else "not-loaded",
    }
    card.memory = {
        "weights_bytes": base.memory.get("weights_bytes"),
        "estimated_bytes": estimated_bytes or base.memory.get("weights_bytes"),
    }
    from .capability_contract import build_contract

    card.contract = build_contract(card)
    if loaded and engine is not None:
        _apply_engine(card, engine)
    return card


def build_model_card(
    model_path: str | Path,
    *,
    model_id: str | None = None,
    model_type_name: str | None = None,
    **state: Any,
) -> ModelCard:
    """The card for the checkpoint at ``model_path``. ``model_type_name`` is a ``ModelType`` member name (``"LLM"``,
    ``"VLM"``...); when omitted the engine's own detector decides."""
    return with_state(
        static_card(model_path, model_id=model_id, model_type_name=model_type_name),
        **state,
    )


def _apply_chat_profile(card: ModelCard, engine: Any) -> None:
    """Reasoning controls the template's text did not give the card's regexes: the rungs and the thinking switch the loaded engine
    probed from the checkpoint's own template (chat_profile)."""
    getter = getattr(engine, "_chat_profile", None)
    if getter is None:
        return
    profile = getter()
    reasoning = card.reasoning
    if not isinstance(reasoning, dict):
        return
    if profile.effort_levels and not reasoning.get("effort_levels"):
        levels = list(profile.effort_levels)
        reasoning.update(
            supported=True,
            effort_levels=levels,
            default_effort=profile.effort_default,
            effort_field="reasoning_effort",
            budget_field="thinking_budget",
            output_field="reasoning_content",
            effort_aliases={
                a: normalize_effort(a, levels)
                for a in ("minimal", "high")
                if normalize_effort(a, levels) in levels
            },
        )
    if profile.reasoning_open and not reasoning.get("supported"):
        reasoning.update(
            supported=True,
            toggle=profile.thinking_switch,
            default_enabled=profile.thinking_default,
            budget_field="thinking_budget",
            output_field="reasoning_content",
        )
    _claim_default_reasoning(reasoning, profile)


_EFFORT_OFF = ("", "none", "off", "false", "disabled")


def _claim_default_reasoning(reasoning: dict, profile: Any) -> None:
    """A template with no enable flag whose generation prompt reasons by itself (it pre-opens the block, or it states a reasoning effort and
    the model opens its own block: Inkling-2) reasons on an empty request; the card says so instead of leaving ``default_enabled`` unclaimed."""
    if (
        not reasoning.get("supported")
        or reasoning.get("default_enabled") is not None
        or reasoning.get("toggle")
    ):
        return
    if profile.thinking_switch:
        return
    effort = str(
        reasoning.get("default_effort") or profile.effort_default or ""
    ).lower()
    if profile.prompt_preopens or (
        profile.reasoning_open
        and reasoning.get("effort_levels")
        and effort not in _EFFORT_OFF
    ):
        reasoning["default_enabled"] = True


def _apply_engine(card: ModelCard, engine: Any) -> None:
    """Runtime facts only a loaded engine knows."""
    try:
        card.serving = _serving(engine)
    except Exception:
        logger.debug("serving facts unavailable", exc_info=True)
    try:
        _apply_chat_profile(card, engine)
    except Exception:
        logger.debug("chat profile facts unavailable", exc_info=True)
    try:
        stats = engine.get_stats() if hasattr(engine, "get_stats") else {}
    except Exception:
        return
    if isinstance(stats, dict) and stats.get("apc") is not None:
        # the engine admitted a prefix cache for this checkpoint (upstream's cache plan decides, sliding-window
        # families included): the loaded fact overrides the config-only prediction
        card.prefix_cache.update(supported=True, active=True, reason=None)
        card.prefix_cache["memory_max_bytes"] = stats["apc"].get("memory_max_bytes")
    elif isinstance(stats, dict) and stats.get("apc_refusal"):
        # the engine refused the prefix cache for this checkpoint (a cache class that cannot be snapshotted): no claim
        card.prefix_cache.update(
            supported=False, active=False, reason=stats["apc_refusal"]
        )


def _readme_paragraphs(text: str) -> tuple[list[str], list[str]]:
    """(base_model ids from the front matter, prose paragraphs) of a README: headings, lists, tables, code, HTML and
    image lines are skipped; links and emphasis are flattened."""
    import re

    lines = text.splitlines()
    bases: list[str] = []
    if lines and lines[0].strip() == "---":
        end = next((i for i in range(1, len(lines)) if lines[i].strip() == "---"), None)
        front = lines[1:end] if end is not None else []
        lines = lines[end + 1 :] if end is not None else []
        for i, raw in enumerate(front):
            if raw.startswith("base_model:"):
                rest = raw.split(":", 1)[1].strip()
                if rest:
                    bases.append(rest.strip("'\""))
                else:
                    for item in front[i + 1 :]:
                        if not item.strip().startswith("-"):
                            break
                        bases.append(item.strip()[1:].strip().strip("'\""))
    paras: list[list[str]] = []
    cur: list[str] = []
    fenced = False
    for raw in lines:
        line = raw.strip()
        if line.startswith("```"):
            fenced = not fenced
            continue
        prose = (
            line
            and not fenced
            and not line.startswith(
                ("#", "-", "* ", ">", "|", "<", "!", "[!", "+", "=")
            )
            and not re.match(r"\d+[.)] ", line)
        )
        if prose:
            cur.append(line)
        elif cur:
            paras.append(cur)
            cur = []
    if cur:
        paras.append(cur)
    out = []
    for para in paras:
        t = " ".join(para)
        t = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", t)
        t = re.sub(r"[*_`]{1,3}", "", t)
        t = re.sub(r"\s+", " ", t).strip()
        if t:
            out.append(t)
    return bases, out


def _is_conversion_note(paragraph: str, *, must_say: bool = True) -> bool:
    """``must_say``: also drop a paragraph without "is a ..." (``introduction`` scores that itself)."""
    import re

    # a lead-in to code ("Or from the command line:") or a fragment is not a description
    if paragraph.endswith(":") or len(paragraph) < 25:
        return True
    if re.search(
        r"\b(this|the) (model|checkpoint|repository|repo|bundle) (was|is|provides|contains|has been)\b.{0,60}\b(quantiz|checkpoint|weights|bundle)"
        r"|\bquantized (using|with|from)\b|\bweight quantization\b|\boriginal model card\b|\bweights are stored\b|\bomlx\b|\bmlx port\b"
        r"|\bone bundle\b|\btask prefix|\bFor more details\b|\bn-gram table\b|\bMLX 変換|\b量子化|^not applicable\b|^(table|figure) \d",
        paragraph,
        re.I,
    ):
        return True
    # a description says what the model is: "X is a ...", "A draft for ...". Usage notes, sizes and test results do not.
    if must_say and not re.search(
        r"\b(is|are) (a|an|the|our|one)\b|^(A|An|We) ", paragraph
    ):
        return True
    return bool(
        re.search(
            r"convert(ed)?\b.*\b(to|into|with|using|from)\b|\bmlx[- ](conversion|format|version|lm|vlm)\b"
            r"|\bconversion of\b|\bfor apple silicon\b|\bmlx-(lm|vlm|audio)\b|\bquantiz(ed|ation) (version|of)\b|\blicen[sc]e\b|\binherits\b",
            # a long introduction may speak of its licence or heritage further down
            paragraph if must_say else paragraph[:250],
            re.I,
        )
    )


def _read_readme(path: Path) -> str | None:
    try:
        with open(path / "README.md", encoding="utf-8", errors="replace") as f:
            return f.read(64 * 1024)
    except OSError:
        return None


def _hub_snapshot(repo: str, hub_cache: Path | None) -> Path | None:
    if "/" not in repo:
        return None
    if hub_cache is None:
        import os

        home = os.environ.get("HF_HOME")
        hub_cache = (
            Path(os.environ.get("HF_HUB_CACHE") or (Path(home) / "hub" if home else ""))
            if (os.environ.get("HF_HUB_CACHE") or home)
            else Path.home() / ".cache" / "huggingface" / "hub"
        )
    snaps = sorted(
        (hub_cache / ("models--" + repo.replace("/", "--")) / "snapshots").glob("*")
    )
    return snaps[-1] if snaps else None


def readme_summary(model_path: Path, hub_cache: Path | None = None) -> str | None:
    """``readme_introduction`` without its source."""
    return readme_introduction(model_path, hub_cache)[0]


def readme_introduction(
    model_path: Path, hub_cache: Path | None = None
) -> tuple[str | None, str | None]:
    """``(text, repository)``; ``repository`` is None for the checkpoint's own README, else the ``base_model`` the text
    is from.

    The first real prose paragraph of the checkpoint's README, as plain text, or None.

    MLX conversion notes ("converted to MLX format from ...", usage and variant boilerplate) are skipped. When the
    checkpoint's own README has nothing else, the README of its `base_model` (read from the local Hugging Face cache
    only, never downloaded) is used. The text is the author's own, never synthesized; None omits the page block.
    """
    text = _read_readme(model_path)
    bases: list[str] = []
    candidates: list[str] = []
    source: str | None = None
    if text:
        bases, paras = _readme_paragraphs(text)
        candidates = [p for p in paras if not _is_conversion_note(p)]
    if not candidates:
        for repo in bases:
            snap = _hub_snapshot(repo, hub_cache)
            upstream = _read_readme(snap) if snap else None
            if upstream:
                candidates = [
                    p
                    for p in _readme_paragraphs(upstream)[1]
                    if not _is_conversion_note(p)
                ]
                if candidates:
                    source, text = repo, upstream
                    break
    if not candidates:
        return None, None
    # the paragraph that says what the model is, wherever the README puts it; else its first prose
    name = (source or model_path.name).rsplit("/", 1)[-1]
    said = introduction(text or "", name)
    return said or _capped(candidates[0]), source


def _capped(text: str) -> str:
    if len(text) <= 600:
        return text
    return text[:600].rsplit(" ", 1)[0].rstrip(".,;: ") + "…"


_SAYS_WHAT = re.compile(
    r"\b(is|are) (a|an|the|our|one)\b|\b(is|are) [\w -]{0,30}[\w]['’]s\b|\b(represents?|consists? of|introduc\w+|releas(e|ing)|"
    r"open-sourc\w+|unif(y|ies)|(family|series) (includes|comprises))\b|^(a|an|meet|welcome to) .{0,80}?\b(models?|series|mllm|llm|vlm)\b",
    re.I,
)
_NOT_AN_INTRODUCTION = re.compile(
    r"\b(install|pip|refer to|see the|click|download|visit|join|recommend\w*|guide|via APIs?|hard switch|soft switch|sampling|benchmark\w*|"
    r"compare[ds]?|feedback|github|discord|technical report|licen[sc]e|cite|citation|for more (details|information)|hardware|bfloat16|"
    r"converted|quantiz\w+|command|snippet|below|temperature|schedule|transformers|advise|latest version|weight repository|deploy\w*|"
    r"leaderboard|elo-based|evaluat\w+|datasets?|for example|here is|set|wins|losses|positive texts|negative texts|"
    r"can be deployed|adapted to|supports controlling|speculative decoding|llama-cli|llama cli|llama-server)\b",
    re.I,
)


_ABOUT_ITSELF = re.compile(r"\b(this (model|repository|generation)|we)\b", re.I)


def introduction(readme: str, name: str) -> str | None:
    """The paragraph of a model's own README that introduces it, or None. The one that names the model and says what it is
    wins over earlier ones: makers put notes on sampling, hardware and news above and below it."""
    words = [w for w in re.split(r"[-_ ]+", name) if len(w) > 2]
    # without its version: the README of "VoxCPM1.5" introduces "VoxCPM"
    first = words[0].lower() if words else ""
    stem = re.match(r"[a-z]{3,}", first)
    family = stem.group(0) if stem else first
    best: tuple[float, str] | None = None
    for i, raw in enumerate(_readme_paragraphs(readme)[1][:40]):
        sentences = re.split(r"(?<=[.!?。])\s+", html.unescape(raw).strip())
        while sentences and sentences[-1].rstrip().endswith(":"):
            sentences.pop()  # "... brings these improvements:" leads into a list that is not here
        p = " ".join(sentences)
        # another program, a benchmark table, a request: an introduction is about the model (or "we", who made it)
        # or a tagline at the head of the README
        about = family in p[:300].lower() or bool(_ABOUT_ITSELF.search(p[:200]))
        about = about or (i == 0 and bool(_SAYS_WHAT.search(p[:220])))
        if len(p) < 40 or not about or _is_conversion_note(p, must_say=False):
            continue
        if not _SAYS_WHAT.search(p[:220]):
            continue
        score = 3.0 - 0.1 * i
        score += 1.0 * (family in p[:160].lower()) + 1.0 * (len(p) >= 90)
        # "MiniCPM-V 4.6 is our ...", not a note that mentions it on the way
        score += 1.5 * p[:60].lower().replace("the ", "", 1).startswith(family)
        score -= 1.5 * len(_NOT_AN_INTRODUCTION.findall(p[:300]))
        if score >= 2.5 and (best is None or score > best[0]):
            best = (score, p)
    return _capped(best[1]) if best else None


def _derive(p: Path, mid: str, model_type_name: str | None) -> ModelCard:
    config = _read_json(p / "config.json") or {}
    if not config:
        idx = _read_json(p / "model_index.json")
        if idx:
            config = {"_class_name": idx.get("_class_name")}
    text_cfg = _text_config(config)
    kind = _kind_for(p, config, model_type_name)
    template = chat_template_text(p) if kind in ("chat", "vlm", "omni") else ""
    quant = quantization_info(config, p)
    block = config.get("quantization") or config.get("quantization_config")
    block = block if isinstance(block, dict) and block.get("bits") else quant
    headers = weight_headers(p)
    weights = model_origin.precision(headers, block)
    if quant is None and weights["bits"]:
        # packed weights whose config does not say so (mflux writes the width into a component's index)
        quant = {
            "bits": next(iter(weights["bits"])),
            "group_size": 64,
            "mode": "affine",
            "layer_groups": {},
        }
    if quant is not None and len(weights["bits"]) > 1:
        quant["weights_by_bits"] = {str(k): v for k, v in weights["bits"].items()}
    params, weight_bytes = count_parameters(p, block or quant)
    ins, outs = _modalities(kind, p, config)
    takes = request_parameters(kind, p, config)
    if kind == "tts" and "ref_audio" in takes:
        ins = [*ins, "audio"]  # the recording whose voice it speaks in
    text_like = kind in ("chat", "vlm", "omni")
    tools_ok = text_like and ("tools" in template or "tool_call" in template)
    archs = config.get("architectures") or (
        [config["_class_name"]] if config.get("_class_name") else []
    )
    family = text_cfg.get("model_type") or config.get("model_type")
    ctx = _context(kind, config, text_cfg)
    from .scoring_engine import scoring_kind, scoring_max_length

    if ctx and scoring_kind(config, str(p)):
        tokenizer_config = _read_json(p / "tokenizer_config.json") or {}
        cap = scoring_max_length(config, tokenizer_config.get("model_max_length"))
        ctx["length"] = ctx["effective"] = min(ctx["length"], cap)
        ctx["serving_cap"] = cap

    max_out = None
    if text_like:
        max_out = (
            min(API_MAX_OUTPUT_TOKENS, ctx["length"])
            if ctx.get("length")
            else API_MAX_OUTPUT_TOKENS
        )

    description, description_from = readme_introduction(p)
    card = ModelCard(
        id=mid,
        display_name=_identity(mid, family, p)["display_name"],
        kind=kind,
        family=family,
        architecture=archs[0] if archs else None,
        parameters=params,
        quantization=quant,
        dtype=weights["dtype"],
        origin={
            **model_origin.origin(p),
            "description_from": description_from,
            # the parameter count leaves lookup tables out; others' counts may hold them
            "lookup_tables": any(model_origin.is_lookup(n) for h in headers for n in h),
        },
        input_modalities=ins,
        output_modalities=outs,
        checkpoint_modalities={
            "input": list(has.inputs),
            "output": list(has.outputs),
            "full_duplex": has.full_duplex,
            # a live talk writes the person's words with a speech recognition beside it (realtime/duplex_captions.py)
            "duplex_captions": has.served_full_duplex,
            "not_served": has.missing(),
        }
        if (has := _senses(kind, p, config))
        else None,
        context=ctx,
        max_output_tokens=max_out,
        reasoning=_reasoning(template, text_cfg, config)
        if text_like
        else {"supported": False},
        tools={
            "supported": tools_ok,
            "parallel": bool(tools_ok and "tool_calls" in template),
            "tool_choice": ["auto", "none", "required", "function"] if tools_ok else [],
        },
        structured_output={
            "json_object": text_like,
            "json_schema": text_like,
            "regex": text_like,
            "grammar": text_like,
            "choice": text_like,
        },
        logprobs={"supported": text_like, "max_top_logprobs": 20 if text_like else 0},
        embeddings=(
            {
                "dimensions": text_cfg.get("hidden_size") or config.get("hidden_size"),
                "pooling": _pooling_mode(p),
                "normalized": True,
            }
            if kind == "embedding" or text_like
            else None
        ),
        audio=_audio(kind, p, config),
        image=_image(kind, p),
        request_parameters=takes,
        speculative=_speculative(kind, p, config),
        prefix_cache=_prefix_cache(kind, config, text_cfg),
        support=_support(kind, p, config),
        supported_parameters=list(TEXT_PARAMETERS) if text_like else [],
        generation_defaults=_generation_defaults(p),
        sampling_defaults=_effective_sampling(p) if text_like else {},
        description=description,
        path=str(p),
    )
    if not tools_ok:
        card.supported_parameters = [
            x
            for x in card.supported_parameters
            if x not in ("tools", "tool_choice", "parallel_tool_calls")
        ]
    if not card.reasoning.get("supported"):
        card.supported_parameters = [
            x
            for x in card.supported_parameters
            if x not in ("reasoning_effort", "enable_thinking", "thinking_budget")
        ]
    elif not card.reasoning.get("effort_levels"):
        card.supported_parameters = [
            x for x in card.supported_parameters if x != "reasoning_effort"
        ]
    if (
        kind == "embedding"
        and card.embeddings is not None
        and not card.embeddings.get("dimensions")
    ):
        card.embeddings["dimensions"] = None
    if kind != "embedding" and not text_like:
        card.embeddings = None
    endpoints = list(_ENDPOINTS.get(kind, []))
    if text_like and "audio" in outs:
        endpoints.append("/v1/omni/speech/stream")
    if kind == "image" and "softness" in takes:  # an upscaler draws nothing from words
        endpoints.remove("/v1/images/generations")
    if kind == "reranker" and any(
        a.endswith("ForSequenceClassification") for a in archs
    ):
        endpoints.append("/v1/classify")
    if kind == "asr" and config.get("model_type") == "whisper":
        endpoints.append("/v1/audio/translations")
    card.api = {
        "endpoints": endpoints,
        "formats": [_API_FORMATS[e] for e in endpoints if e in _API_FORMATS],
        "ollama": (["/api/chat", "/api/generate", "/api/show"] if text_like else [])
        + (["/api/embed"] if kind == "embedding" or text_like else []),
    }
    card.memory = {"weights_bytes": weight_bytes or None}
    return card
