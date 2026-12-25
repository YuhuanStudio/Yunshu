"""Render a ``ModelCard`` in the wire formats clients and gateways already understand.

The ``/v1/models`` entry carries only fields another server defines, with that server's values (the contract table in
docs/guides/API_SURFACE.md, checked by tests/unit/test_model_list_contract.py): OpenAI, Anthropic, OpenRouter, vLLM,
Mistral, LM Studio's ``publisher``, and ``model_type`` in the words gateways share. A field that does not apply to a
model is left out. Everything of our own is under ``yunshu``. LM Studio's and Ollama's routes speak their own words.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from typing import Any, cast

from yunshu_engine import settings
from yunshu_engine.model_card import ModelCard

# OpenRouter's input words are text, image, audio, file, video; its output words add speech, transcription,
# embeddings, rerank and decisions. ``classification`` has no word there.
_OR_INPUT = {"text", "image", "audio", "file", "video"}
_OR_OUTPUT = {
    "embedding": "embeddings",
    "score": "rerank",
    "decision": "decisions",
}
# What an output of this modality is for these kinds, in OpenRouter's words.
_OR_OUTPUT_OF_KIND = {"tts": {"audio": "speech"}, "asr": {"text": "transcription"}}

# The words of OpenRouter's ``supported_parameters``, collected from its live model list (810 models, 2026-12-25).
OPENROUTER_PARAMETERS = frozenset(
    [
        "frequency_penalty",
        "include_reasoning",
        "logit_bias",
        "logprobs",
        "max_completion_tokens",
        "max_tokens",
        "min_p",
        "parallel_tool_calls",
        "prediction",
        "presence_penalty",
        "reasoning",
        "reasoning_effort",
        "repetition_penalty",
        "response_format",
        "seed",
        "stop",
        "strict_tool_schemas",
        "structured_outputs",
        "temperature",
        "tool_choice",
        "tools",
        "top_a",
        "top_k",
        "top_logprobs",
        "top_p",
        "verbosity",
        "web_search_options",
    ]
)
# What the routes of the other kinds honour out of those words, whatever the model.
_ROUTE_PARAMETERS = {
    "image": ["seed"],
    "tts": ["seed"],
    "asr": ["temperature", "seed", "response_format"],
}

# ``model_type``: the words other servers and gateways use (LiteLLM ``mode``, OpenRouter, Yunxin), one
# per kind; our finer kind (vlm, omni, ...) is ``yunshu.kind`` and the modalities say what it sees and hears.
# ``ocr`` (served by /v1/ocr only), ``classifier``, ``decision``, ``drafter`` and ``encoder`` have no common word.
MODEL_TYPE_WORDS = {
    "chat": "chat",
    "vlm": "chat",
    "omni": "chat",
    "asr": "stt",
    "tts": "tts",
    "image": "image_generation",
    "video": "video_generation",
    "sts": "realtime",
    "reranker": "rerank",
}


def model_type_word(kind: str) -> str:
    return MODEL_TYPE_WORDS.get(kind, kind)


# Ollama's capability words for the other kinds (types/model/capability.go). It has none for speech to text (its
# ``audio`` is a chat model that hears), reranking, OCR, classification or video: those say nothing.
_OLLAMA_WORDS = {"tts": "speech", "image": "image", "decision": "decision"}


def _iso(created: int) -> str:
    return datetime.fromtimestamp(created, UTC).isoformat().replace("+00:00", "Z")


def _or_modalities(card: ModelCard) -> tuple[list[str], list[str]]:
    own = _OR_OUTPUT_OF_KIND.get(card.kind, {})
    outs = [own.get(x, _OR_OUTPUT.get(x, x)) for x in card.output_modalities]
    return (
        [x for x in card.input_modalities if x in _OR_INPUT],
        [x for x in outs if x != "classification"],
    )


def _present(d: dict[str, Any]) -> dict[str, Any]:
    """Without the keys that have no value: an owner that fills a field never fills it with nothing."""
    return {k: v for k, v in d.items() if v is not None}


def _quant_label(card: ModelCard) -> str | None:
    return _quant_label_dict(card.quantization)


def _quant_label_dict(q: dict | None) -> str | None:
    if not q or not q.get("bits"):
        return None
    groups = q.get("layer_groups") or {}
    if groups:
        bits = sorted({int(q["bits"])} | {int(b) for b in groups})
        return "mixed-" + "/".join(str(b) for b in bits) + "bit"
    return f"{q['bits']}bit"


def _wire(card: ModelCard, extra: dict | None) -> dict:
    d = card.to_dict()
    d.pop("path", None)
    d["capability_tags"] = card.capabilities()
    d.update(extra or {})
    return d


def openai_model(card: ModelCard, *, detailed: bool = False) -> dict[str, Any]:
    """The ``/v1/models`` entry (see the module's contract)."""
    created = card.created or 0
    ins, outs = _or_modalities(card)
    ctx = card.context.get("length")
    text_like = card.kind in ("chat", "vlm", "omni")
    gen = card.generation_defaults
    architecture: dict[str, Any] = {
        "input_modalities": ins,
        "tokenizer": card.family,
        "instruct_type": None,
    }
    if outs:
        architecture["output_modalities"] = outs
        architecture["modality"] = "+".join(ins) + "->" + "+".join(outs)
    voices = (card.audio or {}).get("voices") if card.kind == "tts" else None
    entry: dict[str, Any] = _present(
        {
            # OpenAI
            "id": card.id,
            "object": "model",
            "created": created,
            "owned_by": "yunshu",
            # Anthropic
            "type": "model",
            "display_name": card.display_name,
            "created_at": _iso(created),
            "lifecycle": "active",
            "max_input_tokens": ctx,
            "max_tokens": card.max_output_tokens,
            "capabilities": capabilities(card),
            # OpenRouter
            "name": card.display_name,
            "canonical_slug": card.id,
            "description": _description(card),
            "context_length": ctx,
            "architecture": architecture,
            "pricing": {
                "prompt": "0",
                "completion": "0",
                "request": "0",
                "image": "0",
            },
            "top_provider": _present(
                {
                    "context_length": ctx,
                    "max_completion_tokens": card.max_output_tokens,
                    "is_moderated": False,
                }
            ),
            "supported_parameters": _or_parameters(card),
            "default_parameters": {
                k: gen[k]
                for k in ("temperature", "top_p", "top_k", "repetition_penalty")
                if k in gen
            }
            if text_like
            else None,
            "supported_voices": voices or None,
            # vLLM
            "root": card.id,
            "parent": None,
            "max_model_len": ctx,
            "permission": [_permission(card.id, created)],
            # LM Studio: who made it
            "publisher": card.developer,
            # the shared word (LiteLLM ``mode``, Yunxin)
            "model_type": model_type_word(card.kind),
        }
    )
    # ``parent`` and ``default_parameters`` are null by their owners' own definition
    entry.setdefault("parent", None)
    entry.setdefault("default_parameters", None)
    # Everything else, in one namespace.
    entry["yunshu"] = _wire(card, None)
    if text_like:
        # What the gateway itself can run for server tools (web search provider, MCP connector).
        from .server_tools import status as _server_tools_status

        entry["yunshu"]["server_tools"] = _server_tools_status()
    if detailed:
        entry["yunshu"]["path"] = card.path
    return entry


def _permission(model_id: str, created: int) -> dict[str, Any]:
    """vLLM's default ``ModelPermission``, which its list always carries."""
    return {
        "id": "modelperm-" + hashlib.sha256(str(model_id).encode()).hexdigest()[:32],
        "object": "model_permission",
        "created": created,
        "allow_create_engine": False,
        "allow_sampling": True,
        "allow_logprobs": True,
        "allow_search_indices": False,
        "allow_view": True,
        "allow_fine_tuning": False,
        "organization": "*",
        "group": None,
        "is_blocking": False,
    }


def _description(card: ModelCard) -> str:
    bits = [card.kind, card.architecture or card.family or ""]
    if card.parameters:
        bits.append(f"{card.parameters / 1e9:.1f}B params")
    label = _quant_label(card)
    if label:
        bits.append(label)
    if card.context.get("length"):
        bits.append(f"{card.context['length']} ctx")
    return ", ".join(b for b in bits if b)


def _or_parameters(card: ModelCard) -> list[str]:
    """What we honour out of OpenRouter's words; the rest of ours is in ``yunshu.supported_parameters``."""
    from yunshu_engine.model_card import OPENROUTER_ALIASES

    out: list[str] = list(_ROUTE_PARAMETERS.get(card.kind, []))
    for p in card.supported_parameters:
        out.append(p)
        out.extend(OPENROUTER_ALIASES.get(p, []))
    return [p for p in dict.fromkeys(out) if p in OPENROUTER_PARAMETERS]


def ollama_show(card: ModelCard | dict) -> dict[str, Any]:
    """Ollama ``/api/show``: ``capabilities`` and ``model_info`` (GGUF-style keys).

    Takes a card or its wire dict (the ``yunshu`` block of a ``/v1/models`` item), because the
    Ollama layer reads models over loopback.
    """
    d = _wire(card, None) if isinstance(card, ModelCard) else card
    kind = d.get("kind", "chat")
    text_like = kind in ("chat", "vlm", "omni")
    caps: list[str] = []
    if text_like:
        caps.append("completion")
    if kind == "embedding":
        caps.append("embedding")
    if (d.get("tools") or {}).get("supported"):
        caps.append("tools")
    if text_like and "image" in d.get("input_modalities", []):
        caps.append("vision")
    if (d.get("reasoning") or {}).get("supported"):
        caps.append("thinking")
    if kind in _OLLAMA_WORDS:
        caps.append(_OLLAMA_WORDS[kind])
    arch = d.get("family") or "unknown"
    params = d.get("parameters")
    ctx = (d.get("context") or {}).get("length")
    info: dict[str, Any] = {"general.architecture": arch}
    if params:
        info["general.parameter_count"] = params
    if ctx:
        info[f"{arch}.context_length"] = ctx
    hidden = (d.get("embeddings") or {}).get("dimensions")
    if hidden:
        info[f"{arch}.embedding_length"] = hidden
    q = d.get("quantization") or {}
    if q.get("bits"):
        info["general.quantization_version"] = 2
    # The loopback wire dict also carries server-tool status; the card itself does not.
    info["yunshu.card"] = {k: v for k, v in d.items() if k != "server_tools"}
    gen = d.get("generation_defaults") or {}
    return {
        "modelfile": f"FROM {d.get('id')}\n",
        "parameters": "\n".join(f"{k} {v}" for k, v in gen.items() if k != "do_sample"),
        "template": "",
        "details": {
            "parent_model": "",
            "format": "mlx",
            "family": arch,
            "families": [arch],
            "parameter_size": f"{params / 1e9:.1f}B" if params else "",
            "quantization_level": _quant_label_dict(q) or "",
        },
        "model_info": info,
        "capabilities": caps,
    }


def capabilities(card: ModelCard) -> dict[str, Any]:
    """Anthropic's ``ModelCapabilities`` (every key present, as its SDK model requires) beside Mistral's flat
    booleans (``mistralai`` ``ModelCapabilities``), each with its owner's meaning."""
    text_like = card.kind in ("chat", "vlm", "omni")
    levels = card.reasoning.get("effort_levels") or []
    aliases = card.reasoning.get("effort_aliases") or {}

    def sup(v: bool) -> dict[str, bool]:
        return {"supported": bool(v)}

    def level(name: str) -> dict[str, bool]:
        return sup(name in levels or name in aliases)

    thinking = bool(card.reasoning.get("supported"))
    tools = bool(card.tools.get("supported"))
    sees = "image" in card.input_modalities
    code = bool(settings.get("YUNSHU_CODE_EXECUTION"))
    web = text_like and settings.get("YUNSHU_WEB_SEARCH_PROVIDER") != "none"
    return {
        "async_tools": sup(False),
        "batch": sup(False),
        "citations": sup(False),
        "code_execution": sup(code),
        "server_tools": {
            "supported": web or (text_like and code),
            "web_search": sup(web),
            "code_execution": sup(text_like and code),
        },
        "context_management": {"supported": True},
        "effort": {
            "supported": bool(levels),
            "low": level("low"),
            "medium": level("medium"),
            "high": level("high"),
            "xhigh": level("xhigh"),
            "max": sup(False),
        },
        "image_input": sup(sees),
        "pdf_input": sup(False),
        "structured_outputs": sup(
            cast(bool, card.structured_output.get("json_schema"))
        ),
        "thinking": {
            "supported": thinking,
            "types": {
                "adaptive": sup(False),
                "between_tools": sup(False),
                # a model that always thinks cannot be told not to
                "disabled": sup(not thinking or bool(card.reasoning.get("toggle"))),
                "enabled": sup(thinking and bool(card.reasoning.get("toggle"))),
            },
        },
        # Mistral
        "completion_chat": text_like,
        "completion_fim": False,
        "function_calling": tools,
        "reasoning": thinking,
        "fine_tuning": False,
        "vision": sees and (text_like or card.kind == "ocr"),
        "ocr": card.kind == "ocr",
        "classification": card.kind == "classifier",
        "moderation": False,
        "embedding": card.kind == "embedding",
        "audio": text_like and "audio" in card.input_modalities,
        "audio_transcription": card.kind == "asr",
        "audio_transcription_realtime": False,
        "audio_speech": card.kind == "tts",
    }
