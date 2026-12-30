"""Per-model capability contract: what a served model accepts, and the 400 for the rest.

The contract is derived from the :class:`~yunshu_engine.model_card.ModelCard` (which is
derived from the checkpoint), so ``/v1/models`` states exactly what the request gate
enforces. A request that uses a feature the model does not have gets an explicit 400 naming
the field, never a silent ignore. A card with no checkpoint evidence (unreadable config)
carries no contract and gates nothing.
"""

from __future__ import annotations

import importlib.util
from typing import Any

from . import settings

_TEXT_KINDS = ("chat", "vlm", "omni")
# Chat content part type -> input modality it needs.
_PART_MODALITY = {
    "image_url": "image",
    "image": "image",
    "image_data": "image",
    "input_image": "image",
    "input_audio": "audio",
    "audio_url": "audio",
    "video_url": "video",
    "video": "video",
}
_CONSTRAINT_FIELDS = (
    "tools",
    "tool_choice",
    "response_format",
    "guided_json",
    "guided_regex",
    "guided_choice",
    "guided_grammar",
    "grammar",
    "json_schema",
    "output_config",
    "output_format",
)


def _llguidance() -> bool:
    return importlib.util.find_spec("llguidance") is not None


def _cache_tiers(card: Any) -> list[dict]:
    pc = card.prefix_cache or {}
    if not pc.get("supported"):
        return []
    tiers: list[dict] = [{"tier": "ram", "kind": pc.get("kind")}]
    # every served model, text-only included, keeps its prefix cache in the APC (RAM, then the SSD tier)
    if settings.get_bool("YUNSHU_APC_DISK"):
        tiers.append({"tier": "ssd", "kind": "apc"})
    return tiers


def _embeddings(card: Any) -> dict:
    """What ``/v1/embeddings`` returns for this model: vector size, pooling, normalisation and the request options."""
    emb = card.embeddings or {}
    supported = card.kind == "embedding"
    return {
        "supported": supported,
        "dimensions": emb.get("dimensions") if supported else None,
        "pooling": emb.get("pooling") if supported else None,
        "normalized": bool(emb.get("normalized")) if supported else False,
        # `dimensions` shortens the vector (Matryoshka) and the router renormalises it to unit length
        "dimensions_option": "truncate_then_renormalize" if supported else None,
        "encoding_formats": ["float", "base64"] if supported else [],
    }


def build_contract(card: Any) -> dict:
    """The contract object served under ``yunshu.contract`` for ``card``."""
    text = card.kind in _TEXT_KINDS
    spec = card.speculative or {}
    so = card.structured_output or {}
    llg = _llguidance()
    return {
        "tools": {
            "supported": text,
            "mode": ("template" if card.tools.get("supported") else "prompt")
            if text
            else None,
            "parallel": bool(card.tools.get("parallel")),
            "tool_choice": ["auto", "none", "required", "function"] if text else [],
        },
        "structured_output": {
            "json_object": bool(so.get("json_object")),
            # In-house subset first; schemas outside it are enforced by llguidance.
            "json_schema": {
                "supported": bool(so.get("json_schema")),
                "engines": ["in-house", "llguidance"] if llg else ["in-house"],
            },
            "regex": bool(so.get("regex")),
            "choice": bool(so.get("choice")),
            "grammar": {
                "supported": bool(so.get("grammar")) and llg,
                "syntax": "lark" if llg else None,
                "engine": "llguidance" if llg else None,
            },
        },
        "logprobs": {
            **dict(card.logprobs),
            "prompt": {
                "supported": bool((card.logprobs or {}).get("supported")),
                "routes": {
                    "/v1/chat/completions": "non-streaming",
                    "/v1/completions": "streaming and non-streaming",
                }
                if (card.logprobs or {}).get("supported")
                else {},
            },
        },
        "embeddings": _embeddings(card),
        "media": {
            "input": [m for m in card.input_modalities if m != "text"],
            "output": [m for m in card.output_modalities if m != "text"],
        },
        "reasoning": {
            "supported": bool(card.reasoning.get("supported")),
            "effort_levels": card.reasoning.get("effort_levels") or [],
            "unsupported_policy": "accepted without effect",
        },
        "speculative": {
            "mode": spec.get("method") or "none",
            "lossless": spec.get("lossless"),
        },
        "cache_tiers": _cache_tiers(card),
        "context": {
            "length": (card.context or {}).get("length"),
            "max_output_tokens": card.max_output_tokens,
            # nothing is cut silently: a prompt that leaves no room is a 400, and max_tokens is
            # lowered to the room that is left (the granted value is reported in x_yunshu)
            "policy": {
                "prompt_overflow": "400",
                "max_tokens": "clamped to the remaining window",
                "silent_truncation": False,
            },
        },
        "seed": {
            "supported": text,
            # the token drawn at position g is a function of (logits, seed, g); n > 1 uses seed + index
            "sampler": "position-keyed",
            "scope": "same checkpoint and build",
            "speculation_invariant": (spec.get("method") or "none") != "none",
        },
        "admission": {
            "queue_limit": settings.get_int("YUNSHU_QUEUE_LIMIT"),
            "queue_full": {"status": 429, "retry_after": True},
            "memory_pressure": {"status": 503, "retry_after": True},
            "deadline": {"header": "X-Yunshu-Deadline-Ms", "status": 504},
        },
        "unsupported_fields": "400",
    }


def _asked_outputs(body: dict):
    """``(request field, card flag)`` of every constrained form ``body`` asks for."""
    form = body.get("response_format")
    kind = form.get("type") if isinstance(form, dict) else None
    if kind in ("json_object", "json_schema", "regex", "choice", "grammar"):
        yield f"response_format.type={kind}", kind
    if kind == "structural_tag":
        yield "response_format.type=structural_tag", "grammar"
    if body.get("json_schema") is not None:
        yield "json_schema", "json_schema"
    config = body.get("output_config")
    for field, form in (
        (
            "output_config.format",
            config.get("format") if isinstance(config, dict) else None,
        ),
        ("output_format", body.get("output_format")),
    ):
        if isinstance(form, dict) and form.get("type") == "json_schema":
            yield field, "json_schema"
    for field, flag in (
        ("guided_json", "json_schema"),
        ("guided_regex", "regex"),
        ("guided_choice", "choice"),
        ("guided_grammar", "grammar"),
    ):
        if body.get(field):
            yield field, flag
    grammar = body.get("grammar")
    if grammar:
        kind = grammar.get("type") if isinstance(grammar, dict) else "cfg"
        flag = {"json": "json_schema", "regex": "regex", "choice": "choice"}.get(
            kind if isinstance(kind, str) else "", "grammar"
        )
        yield "grammar", flag


def has_evidence(card: Any) -> bool:
    return bool(card.family or card.architecture)


def unsupported(card: Any, body: dict) -> list[str]:
    """Reasons ``body`` (a chat request) uses what ``card``'s model lacks."""
    if card is None or not has_evidence(card):
        return []
    out: list[str] = []
    text = card.kind in _TEXT_KINDS
    if not text:
        if body.get("_generate_text"):
            out.append(f"a {card.kind} model does not generate text")
        for f in _CONSTRAINT_FIELDS + ("logprobs",):
            if body.get(f):
                out.append(f"{f}: a {card.kind} model does not generate text")
        if body.get("prompt_logprobs") is not None:
            out.append(f"prompt_logprobs: a {card.kind} model does not generate text")
    else:
        # the flags the card advertises are the ones the request is held to
        flags = build_contract(card)["structured_output"]
        for field, flag in _asked_outputs(body):
            have = flags[flag]
            if not (have["supported"] if isinstance(have, dict) else have):
                why = (
                    "" if flag != "grammar" or _llguidance() else " (needs llguidance)"
                )
                out.append(f"{field}: {flag} output is not available{why}")
        if body.get("logprobs") and not (card.logprobs or {}).get("supported"):
            out.append("logprobs: this model reports none")
        if body.get("prompt_logprobs") is not None and not (card.logprobs or {}).get(
            "supported"
        ):
            out.append("prompt_logprobs: this model reports none")
    wants_audio = "audio" in (body.get("modalities") or []) or bool(body.get("audio"))
    if wants_audio and "audio" not in set(card.output_modalities):
        out.append("modalities: this model does not produce audio output")
    for modality in body.get("modalities") or []:
        if modality != "audio" and modality not in card.output_modalities:
            out.append(f"modalities: this model does not produce {modality} output")
    # reasoning_effort / thinking_budget on a model without a reasoning mode are
    # accepted and have no effect (the card says so): coding agents send an effort on
    # every request whatever model they point at, and a 400 would break them.
    allowed = set(card.input_modalities)
    seen: set[str] = set()
    for part in _iter_parts(body.get("messages") or []):
        need = _PART_MODALITY.get(str(part.get("type")))
        if need and need not in allowed and need not in seen:
            seen.add(need)
            out.append(
                f"messages.content[type={part['type']}]: this model accepts "
                f"{'/'.join(sorted(allowed)) or 'no'} input, not {need}"
            )
    return out


def _iter_parts(node: Any):
    """Every content part of a message list, however the dialect nests it.

    Chat: ``messages[].content[]``; Anthropic: the same plus ``tool_result`` blocks whose
    ``content`` is itself a block list; Responses: ``input[]`` items that are parts
    themselves or messages holding parts.
    """
    if isinstance(node, list):
        for item in node:
            yield from _iter_parts(item)
    elif isinstance(node, dict):
        if "type" in node and node["type"] in _PART_MODALITY:
            yield node
        for key in ("content", "output"):
            if isinstance(node.get(key), list):
                yield from _iter_parts(node[key])
