"""A resolved sampling dict + per-request fields -> CanonicalRequest (MCP ``generate``, realtime sessions)."""

from __future__ import annotations

from typing import Any, cast

from ..request import CanonicalRequest

# the sampling keys ``sampling_defaults.fill_sampling`` resolves from a model's defaults
SAMPLING_KEYS = (
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "repetition_penalty",
    "frequency_penalty",
    "presence_penalty",
)


def parse(
    sampling: dict[str, Any], *, max_tokens: int | None, **fields: Any
) -> CanonicalRequest:
    """``sampling`` holds the resolved values of ``SAMPLING_KEYS``; ``fields`` are any other
    ``CanonicalRequest`` fields (stop, seed, enable_thinking, logit_bias, tool_kwargs, ...)."""
    fields.setdefault("priority", 0)  # the engine's own default; None is not a priority
    return CanonicalRequest(
        max_tokens=max_tokens,
        **{k: cast(Any, sampling.get(k)) for k in SAMPLING_KEYS},
        **fields,
    )
