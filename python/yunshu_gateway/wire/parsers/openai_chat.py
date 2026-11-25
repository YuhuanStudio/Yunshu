"""OpenAI Chat Completions body -> CanonicalRequest."""

from __future__ import annotations

from typing import Any

from ..request import CanonicalRequest, native_tool_kwargs, sampler_extras


def parse(
    req: Any, *, json_schema: Any = None, native_tools: list | None = None
) -> CanonicalRequest:
    """``req`` is a ``ChatCompletionRequest``; ``json_schema`` the already-resolved constraint,
    ``native_tools`` the tool definitions an engine template renders itself (or None)."""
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
        logit_bias=req.logit_bias
        or None,  # int keys, range-checked by the model validator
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
        # only the non-stream body carries prompt logprobs; a stream never reads them
        prompt_logprobs=None if req.stream else req.prompt_logprobs,
        spec_decode=req.spec_decode,
        priority=req.priority,
        timeout=req.timeout,
        json_schema=json_schema,
        tool_kwargs=native_tool_kwargs(
            native_tools, req.tool_choice, req.parallel_tool_calls
        ),
        extra={
            "prompt_cache_key": req.prompt_cache_key,
            "prompt_cache_retention": req.prompt_cache_retention,
            "prompt_cache_options": req.prompt_cache_options,
            "chat_template_kwargs": req.chat_template_kwargs,
            "lora_adapter": req.lora_adapter or None,
        },
    )
