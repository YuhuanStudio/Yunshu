"""The one resolver of a model's context window (no MLX import).

Four callers used to keep four key lists (model card, engine, gateway guard, ``/tokenize``); a checkpoint that spells the window
another way (Inkling-2: ``text_config.model_max_length``) got no prompt guard at all. Order of trust: the live model's own
attributes, then the checkpoint config (top level, then its text-like sub-configs, never a vision / audio / draft head), then the
tokenizer's ``model_max_length`` (untrusted: often a stale default, so the over-long-prompt guard skips it).
"""

from __future__ import annotations

from typing import Any

# window keys in the order a family is most likely to mean "the prompt window" (the last two are the older fallbacks)
KEYS = (
    "max_position_embeddings",
    "max_sequence_length",
    "max_seq_len",
    "max_context_length",
    "max_context",
    "context_length",
    "model_max_length",
    "n_positions",
    "n_ctx",
    "seq_length",
    "max_len",
)
_SKIP_PART = (
    "vision",
    "audio",
    "image",
    "mtp",
    "draft",
    "speech",
    "talker",
    "code2wav",
    "encoder",
    "video",
)
_UNSET = 2**40  # transformers' "no limit" sentinel is int(1e30)


def _positive(v: Any) -> int | None:
    return (
        int(v)
        if isinstance(v, int) and not isinstance(v, bool) and 0 < v < _UNSET
        else None
    )


def _sub_configs(config: dict, depth: int = 2):
    """The config, then its text-like nested configs (``text_config``, ``thinker_config.text_config``, ``llm_config`` ...)."""
    yield "", config
    if depth <= 0:
        return
    for name, part in config.items():
        if (
            isinstance(part, dict)
            and name.endswith("config")
            and not any(s in name for s in _SKIP_PART)
        ):
            for label, sub in _sub_configs(part, depth - 1):
                yield (f"{name}.{label}" if label else name), sub


def _reserved_positions(part: dict) -> int:
    """RoBERTa counts positions from ``pad_token_id + 1``: bge-m3's 8194 rows of the table hold 8192 tokens."""
    kind = str(part.get("model_type") or "").replace("-", "_")
    if kind not in ("roberta", "xlm_roberta", "camembert"):
        return 0
    return int(part.get("pad_token_id") or 0) + 1


def from_config(config: Any) -> tuple[int, str] | None:
    """(window, "<path>.<key>") from a checkpoint config dict, or None."""
    if not isinstance(config, dict):
        return None
    parts = list(_sub_configs(config))
    # the text part first: a wrapper config's own window can be a vision / processor default
    parts.sort(
        key=lambda lp: (
            0
            if "text" in lp[0] or "llm" in lp[0] or "language" in lp[0]
            else 1
            if lp[0] == ""
            else 2
        )
    )
    for key in KEYS:
        for label, part in parts:
            v = _positive(part.get(key))
            if v and key == "max_position_embeddings":
                v -= _reserved_positions(part)
            if v:
                return v, f"{label + '.' if label else ''}{key}"
    return None


def from_object(obj: Any) -> tuple[int, str] | None:
    """(window, source) from a live model or its ``args`` / ``config`` object."""
    for attr in ("max_seq_len", "max_position_embeddings"):
        v = _positive(getattr(obj, attr, None))
        if v:
            return v, f"model.{attr}"
    for sub in ("config", "args"):
        s = getattr(obj, sub, None)
        if s is None:
            continue
        if isinstance(s, dict):
            hit = from_config(s)
            if hit:
                return hit[0], f"model.{sub}.{hit[1]}"
            continue
        for key in KEYS:
            v = _positive(getattr(s, key, None))
            if v:
                return v, f"model.{sub}.{key}"
    return None


def resolve(
    *,
    model: Any = None,
    config: Any = None,
    tokenizer: Any = None,
    trusted_only: bool = False,
) -> tuple[int, str] | None:
    """(window, source) or None when nothing says."""
    if model is not None:
        hit = from_object(model)
        if hit:
            return hit
    hit = from_config(config)
    if hit:
        return hit
    if trusted_only or tokenizer is None:
        return None
    v = _positive(getattr(tokenizer, "model_max_length", None))
    return (v, "tokenizer.model_max_length") if v else None
