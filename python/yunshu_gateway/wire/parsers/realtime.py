"""Realtime session + ``response.create`` config -> CanonicalRequest (the text cascade's generation)."""

from __future__ import annotations

from typing import Any, cast

from ...realtime import session_config
from ..request import CanonicalRequest

_SAMPLED = (
    "top_p",
    "top_k",
    "min_p",
    "repetition_penalty",
    "frequency_penalty",
    "presence_penalty",
)


def parse(
    session: Any,
    config: dict,
    *,
    model_path: Any,
    tool_kwargs: dict | None = None,
) -> CanonicalRequest:
    """``session`` is a ``SessionConfig``, ``config`` the per-response overrides. Sampling the client never set
    comes from the model's generation_config, then the API default (``sampling_defaults``); a per-response
    value that is not a number falls back to the session's."""
    from ...sampling_defaults import fill_sampling

    # the per-response cap is `max_response_output_tokens`; the string coercion ("inf") is the session's
    max_tokens = session_config._coerce_max_response_tokens(
        config.get("max_response_output_tokens", session.max_response_output_tokens),
        session.max_response_output_tokens,
    )
    temperature = config.get("temperature", session.temperature)
    try:
        temperature = float(temperature)
    except (TypeError, ValueError):
        temperature = session.temperature
    explicit = session._explicit_sampling
    smp: dict = {
        f: (getattr(session, f, None) if f in explicit else None) for f in _SAMPLED
    }
    smp["temperature"] = (
        temperature if ("temperature" in config or "temperature" in explicit) else None
    )
    fill_sampling(smp, model_path)
    return CanonicalRequest(
        max_tokens=max_tokens,
        temperature=smp["temperature"],
        top_p=smp["top_p"],
        top_k=smp["top_k"],
        min_p=smp["min_p"],
        repetition_penalty=smp["repetition_penalty"],
        frequency_penalty=smp["frequency_penalty"],
        presence_penalty=smp["presence_penalty"],
        logit_bias=getattr(session, "logit_bias", None),
        **{
            k: cast(Any, getattr(session, k, None))
            for k in session_config.SessionConfig.EXTRA_SAMPLERS
        },
        enable_thinking=getattr(session, "enable_thinking", False),
        thinking_budget=config.get("thinking_budget"),
        stop=config.get("stop") or getattr(session, "stop", None),
        stop_token_ids=config.get("stop_token_ids"),
        seed=getattr(session, "seed", None),
        tool_kwargs=tool_kwargs or {},
    )
