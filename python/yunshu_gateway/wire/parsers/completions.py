"""OpenAI legacy /v1/completions body -> CanonicalRequest."""

from __future__ import annotations

from typing import Any

from ..request import CanonicalRequest, sampler_extras


def parse(req: Any, *, json_schema: Any = None) -> CanonicalRequest:
    """``req`` is a ``CompletionRequest``. ``logprobs`` is the alternatives count in this
    protocol; the engine's boolean and its ``top_logprobs`` are derived at the call site."""
    return CanonicalRequest(
        max_tokens=req.effective_max_tokens(),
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
        logit_bias=req.logit_bias or None,
        seed=req.seed,
        min_tokens=req.min_tokens,
        ignore_eos=req.ignore_eos,
        suppress_tokens=req.suppress_tokens,
        stop=req.stop,
        stop_token_ids=req.stop_token_ids,
        enable_thinking=req.enable_thinking,
        thinking_budget=req.thinking_budget,
        reasoning_effort=req.reasoning_effort,
        logprobs=req.logprobs > 0 if req.logprobs is not None else False,
        top_logprobs=(
            req.top_logprobs if req.top_logprobs is not None else req.logprobs
        ),
        prompt_logprobs=req.prompt_logprobs,
        spec_decode=req.spec_decode,
        priority=req.priority,
        timeout=req.timeout,
        json_schema=json_schema,
        extra={"logits_processors": req.logits_processors},
    )
