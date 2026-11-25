"""OpenAI Responses body -> CanonicalRequest."""

from __future__ import annotations

from typing import Any

from ..request import (
    CanonicalRequest,
    cache_kwargs,
    native_tool_kwargs,
    normalize_logit_bias,
    sampler_extras,
)


def parse(
    req: Any, engine: Any, *, json_schema: Any = None, logit_bias: dict | None = None
) -> CanonicalRequest:
    """``req`` is a ``ResponsesRequest``. ``logit_bias`` is the already-normalised map when the
    handler validated it up front; otherwise it is normalised here (``RequestError`` on a bad value)."""
    return CanonicalRequest(
        max_tokens=req.max_output_tokens,
        temperature=req.temperature,
        top_p=req.top_p,
        top_k=req.top_k,
        min_p=req.min_p,
        top_n_sigma=req.top_n_sigma,
        repetition_penalty=req.repetition_penalty,
        frequency_penalty=req.frequency_penalty,
        presence_penalty=req.presence_penalty,
        xtc_probability=req.xtc_probability,
        xtc_threshold=req.xtc_threshold,
        **sampler_extras(req),
        logit_bias=logit_bias
        if logit_bias is not None
        else normalize_logit_bias(req.logit_bias),
        seed=req.seed,
        min_tokens=req.min_tokens,
        ignore_eos=req.ignore_eos,
        suppress_tokens=req.suppress_tokens,
        stop=req.stop,
        stop_token_ids=req.stop_token_ids,
        enable_thinking=req.enable_thinking,
        thinking_budget=req.thinking_budget,
        reasoning_effort=req.reasoning_effort,
        logprobs=req.logprobs,
        top_logprobs=req.top_logprobs,
        spec_decode=req.spec_decode,
        priority=req.priority,
        timeout=req.timeout,
        json_schema=json_schema,
        tool_kwargs=native_tool_kwargs(
            getattr(req, "_native_tools", None),
            req.tool_choice,
            req.parallel_tool_calls,
            only_when_forced=True,
        ),
        extra={
            **cache_kwargs(
                engine,
                prompt_cache_key=req.prompt_cache_key,
                prompt_cache_retention=req.prompt_cache_retention,
                prompt_cache_options=req.prompt_cache_options,
            ),
            "logits_processors": req.logits_processors,
        },
    )
