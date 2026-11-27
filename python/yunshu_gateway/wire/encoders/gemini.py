"""Canonical events -> Gemini ``GenerateContentResponse`` objects (stream chunks and bodies)."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterable, AsyncIterator
from typing import Any

from ..events import Event
from ..fold import Completion, parse_arguments

# canonical (OpenAI) finish reason -> Gemini FinishReason
FINISH_REASONS = {
    "stop": "STOP",
    "tool_calls": "STOP",
    "length": "MAX_TOKENS",
    "content_filter": "SAFETY",
}


def finish_reason(reason: str | None) -> str:
    return FINISH_REASONS.get(reason or "stop", "OTHER")


def usage_metadata(usage: dict | None) -> dict | None:
    """Gemini counts thoughts apart from candidates; OpenAI's completion count includes them."""
    if not usage:
        return None
    prompt = int(usage.get("prompt_tokens") or 0)
    completion = int(usage.get("completion_tokens") or 0)
    thoughts = int(
        (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
    )
    cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    out: dict[str, Any] = {
        "promptTokenCount": prompt,
        "candidatesTokenCount": max(completion - thoughts, 0),
        "totalTokenCount": prompt + completion,
        "promptTokensDetails": [{"modality": "TEXT", "tokenCount": prompt}],
        "candidatesTokensDetails": [
            {"modality": "TEXT", "tokenCount": max(completion - thoughts, 0)}
        ],
    }
    if thoughts:
        out["thoughtsTokenCount"] = thoughts
    if cached:
        out["cachedContentTokenCount"] = cached
    return out


def function_call_part(call: dict) -> dict:
    fc: dict[str, Any] = {
        "name": call["name"],
        "args": parse_arguments(call.get("arguments")),
    }
    if call.get("id"):
        fc["id"] = call["id"]
    return {"functionCall": fc}


def logprobs_result(tokens: list[dict]) -> dict:
    """Gemini ``LogprobsResult`` for per-token entries in OpenAI's shape."""

    def cand(t: dict) -> dict:
        return {"token": t.get("token", ""), "logProbability": t.get("logprob", 0.0)}

    return {
        "chosenCandidates": [cand(t) for t in tokens],
        "topCandidates": [
            {"candidates": [cand(x) for x in t.get("top_logprobs") or []]}
            for t in tokens
        ],
    }


def avg_logprobs(tokens: list[dict]) -> float | None:
    vals = [t["logprob"] for t in tokens if isinstance(t.get("logprob"), (int, float))]
    return sum(vals) / len(vals) if vals else None


def _chunk(
    parts: list[dict],
    *,
    response_id: str,
    model: str,
    finish: str | None = None,
    usage: dict | None = None,
    logprobs: list[dict] | None = None,
    avg: float | None = None,
) -> dict:
    cand: dict[str, Any] = {"content": {"role": "model", "parts": parts}, "index": 0}
    if finish is not None:
        cand["finishReason"] = finish
    if logprobs:
        cand["logprobsResult"] = logprobs_result(logprobs)
    if avg is not None:
        cand["avgLogprobs"] = avg
    out: dict[str, Any] = {
        "candidates": [cand],
        "modelVersion": model,
        "responseId": response_id,
    }
    if usage:
        out["usageMetadata"] = usage
    return out


async def encode_stream(
    events: AsyncIterable[Event], model: str, *, include_thoughts: bool = False
) -> AsyncIterator[dict]:
    """One response object per text / thought / tool-call event, then the closing object with
    the finish reason and the usage."""
    rid = uuid.uuid4().hex[:22]
    usage: dict | None = None
    finish = "stop"
    seen: list[dict] = []
    async for ev in events:
        if ev.logprobs:
            seen.extend(ev.logprobs)
        if ev.kind == "logprobs":
            yield _chunk(
                [{"text": ""}], response_id=rid, model=model, logprobs=ev.logprobs
            )
        elif ev.kind == "text":
            yield _chunk(
                [{"text": ev.text}],
                response_id=rid,
                model=model,
                logprobs=ev.logprobs,
            )
        elif ev.kind == "reasoning":
            if include_thoughts:
                yield _chunk(
                    [{"text": ev.text, "thought": True}],
                    response_id=rid,
                    model=model,
                    logprobs=ev.logprobs,
                )
        elif ev.kind == "tool_call":
            yield _chunk([function_call_part(ev.tool)], response_id=rid, model=model)
        elif ev.kind == "usage":
            usage = ev.output
        elif ev.kind == "finish":
            finish = ev.text
    yield _chunk(
        [{"text": ""}],
        response_id=rid,
        model=model,
        finish=finish_reason(finish),
        usage=usage_metadata(usage),
        avg=avg_logprobs(seen),
    )


def body(done: Completion, model: str, *, include_thoughts: bool = False) -> dict:
    """The non-stream response for a folded completion."""
    parts: list[dict] = []
    if include_thoughts and done.reasoning:
        parts.append({"text": done.reasoning, "thought": True})
    if done.text or not done.tool_calls:
        parts.append({"text": done.text})
    parts.extend(function_call_part(c) for c in done.tool_calls)
    return _chunk(
        parts,
        response_id=uuid.uuid4().hex[:22],
        model=model,
        finish=finish_reason(done.finish),
        usage=usage_metadata(done.usage),
        logprobs=done.logprobs,
        avg=avg_logprobs(done.logprobs),
    )
