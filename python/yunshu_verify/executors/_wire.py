"""Shared helpers of the model-behaviour executors: one chat generation (plain or streamed) reduced to a small record.

``Gen`` keeps what the checks compare (text, reasoning, tool calls, token strings, usage), never the raw captures.
Transport failures and non-2xx answers raise ``Fail`` so the cell is FAIL with the status in the reason; an
exception from the HTTP client itself is INFRA by the runner's rule.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, cast

from . import Ctx, Fail
from ._client import post_json

CHAT = "/v1/chat/completions"
SPEC_ZERO = {"responses": 0, "missing": 0, "mode": None, "drafted": 0, "accepted": 0}


def _add_depth(total: list[list[int]], rows: Any) -> list[list[int]]:
    """Per draft position [drafted, accepted] added up (``rows``: x_yunshu.speculative.per_depth entries or a summed list)."""
    for pos, row in enumerate(rows or []):
        d, a = (
            (row.get("drafted"), row.get("accepted"))
            if isinstance(row, dict)
            else (row[0], row[1])
        )
        while len(total) <= pos:
            total.append([0, 0])
        total[pos][0] += int(d or 0)
        total[pos][1] += int(a or 0)
    return total


def spec_counts(x_yunshu: dict | None) -> dict:
    """One response's speculation counters from its ``x_yunshu`` object (``missing`` 1 when the response carried none)."""
    if not isinstance(x_yunshu, dict) or "speculative" not in x_yunshu:
        return {**SPEC_ZERO, "responses": 1, "missing": 1}
    spec = (
        x_yunshu["speculative"] or {}
    )  # spec off is null; the engine reports drafted None for zero
    return {
        **SPEC_ZERO,
        "responses": 1,
        "mode": spec.get("mode"),
        "drafted": int(spec.get("drafted") or 0),
        "accepted": int(spec.get("accepted") or 0),
        "per_depth": _add_depth([], spec.get("per_depth")),
    }


def spec_sum(*parts: dict) -> dict:
    """The counters of several responses added up (``mode`` of the last one that has one)."""
    out: dict[str, Any] = dict(SPEC_ZERO)
    for p in parts:
        for k in ("responses", "missing", "drafted", "accepted"):
            out[k] += int(p.get(k) or 0)
        out["mode"] = p.get("mode") or out["mode"]
        _add_depth(out.setdefault("per_depth", []), p.get("per_depth"))
    return out


@dataclass
class Gen:
    content: str = ""
    reasoning: str = ""
    tool_calls: list[dict] = field(default_factory=list)
    finish: str | None = None
    usage: dict = field(default_factory=dict)
    tokens: list[str] = field(
        default_factory=list
    )  # token strings from logprobs, when asked for
    logprobs: list[float] = field(default_factory=list)
    spec: dict = field(default_factory=lambda: spec_counts(None))  # x_yunshu counters
    ttft_s: float | None = (
        None  # streamed only: request sent -> first content / reasoning / tool-call delta
    )

    @property
    def cached(self) -> int:
        return int(
            (self.usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        )

    @property
    def reasoning_tokens(self) -> int:
        return int(
            (self.usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
            or 0
        )


def model_key(ctx: Ctx) -> str:
    """The catalog id a spec table (per_model, stock_never_closes, recall_ceiling) is keyed on; the served name is only the fallback."""
    return str((ctx.model or {}).get("id") or ctx.vars["model"])


def card(ctx: Ctx) -> dict:
    """The served model's card (``/v1/models/{id}``); every flag a cell compares against is read from it."""
    r = ctx.client.get(f"/v1/models/{ctx.vars['model']}")
    if r.status_code != 200:
        raise Fail(f"GET /v1/models/{ctx.vars['model']} -> {r.status_code}")
    return cast("dict[str, Any]", r.json())


def messages(prompt: str, system: str | None = None) -> list[dict]:
    return ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": prompt}
    ]


def _fold_lp(g: Gen, lp: dict | None) -> None:
    for t in (lp or {}).get("content") or []:
        g.tokens.append(t.get("token", ""))
        g.logprobs.append(float(t.get("logprob", 0.0)))


def chat(ctx: Ctx, body: dict, *, stream: bool = False) -> Gen:
    """One generation; ``body`` is the request (model defaults to the served one, temperature to 0)."""
    body = {"model": ctx.vars["model"], "temperature": 0, **body}
    g = Gen()
    if not stream:
        r = ctx.client.post(CHAT, json=body)
        if r.status_code != 200:
            raise Fail(f"POST {CHAT} -> {r.status_code}: {r.text[:200]}")
        j = r.json()
        ch = j["choices"][0]
        m = ch.get("message") or {}
        g.content, g.reasoning = (
            m.get("content") or "",
            m.get("reasoning_content") or "",
        )
        g.tool_calls, g.finish, g.usage = (
            m.get("tool_calls") or [],
            ch.get("finish_reason"),
            j.get("usage") or {},
        )
        _fold_lp(g, ch.get("logprobs"))
        g.spec = spec_counts(j.get("x_yunshu"))
        return g
    body = {**body, "stream": True, "stream_options": {"include_usage": True}}
    calls: dict[int, dict] = {}
    xobj = None  # the x_yunshu object rides on the usage chunk
    t0 = time.monotonic()
    with ctx.client.stream("POST", CHAT, json=body) as r:
        if r.status_code != 200:
            raise Fail(f"POST {CHAT} (stream) -> {r.status_code}: {r.read()[:200]!r}")
        for line in r.iter_lines():
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                continue
            ev = json.loads(line[5:])
            xobj = ev.get("x_yunshu", xobj)
            g.usage = ev.get("usage") or g.usage
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                if g.ttft_s is None and (
                    d.get("content")
                    or d.get("reasoning_content")
                    or d.get("tool_calls")
                ):
                    g.ttft_s = time.monotonic() - t0
                g.content += d.get("content") or ""
                g.reasoning += d.get("reasoning_content") or ""
                g.finish = ch.get("finish_reason") or g.finish
                _fold_lp(g, ch.get("logprobs"))
                for tc in d.get("tool_calls") or []:
                    cur = calls.setdefault(
                        tc.get("index", 0),
                        {
                            "id": "",
                            "type": "function",
                            "function": {"name": "", "arguments": ""},
                        },
                    )
                    cur["id"] = tc.get("id") or cur["id"]
                    f = tc.get("function") or {}
                    cur["function"]["name"] += f.get("name") or ""
                    cur["function"]["arguments"] += f.get("arguments") or ""
    g.tool_calls = [calls[k] for k in sorted(calls)]
    g.spec = spec_counts(xobj)
    return g


def post(ctx: Ctx, path: str, body: dict) -> dict:
    return post_json(ctx, path, body)


def thinking_off(c: dict) -> dict:
    """Request fields that turn thinking off, or {} for a model whose template has no toggle."""
    return (
        {"enable_thinking": False}
        if ((c.get("yunshu") or {}).get("reasoning") or {}).get("toggle")
        else {}
    )


def thinking_on(c: dict) -> dict:
    """Request fields that turn thinking on for a model whose template has a toggle and defaults it off (gemma-4), else {}."""
    r = (c.get("yunshu") or {}).get("reasoning") or {}
    return (
        {"enable_thinking": True}
        if r.get("toggle") and not r.get("default_enabled")
        else {}
    )


def timed_stream(
    client,
    model: str,
    prompt: str,
    max_tokens: int = 48,
    messages: list[dict] | None = None,
    min_tokens: int | None = None,
) -> dict:
    """One greedy streamed completion: TTFT (s), decode tokens/s after the first token, the token strings and the reply text.
    ``messages`` replaces the single user turn (a follow-up turn carries the conversation so far). ``min_tokens``: the engine masks EOS until N tokens
    (a decode-rate cell forces its length; an instruct model would rather answer in 1-3 tokens)."""
    body = {
        "model": model,
        "messages": messages or [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "enable_thinking": False,
        "logprobs": True,
        "top_logprobs": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        **({"min_tokens": min_tokens} if min_tokens else {}),
    }
    t0 = time.monotonic()
    first = last = None
    tokens: list[str] = []
    text: list[str] = []
    reply_ids: list[int] = []
    ids_complete = True
    stamps: list[
        tuple[float, int]
    ] = []  # (monotonic arrival time, tokens so far) of every chunk that carried tokens
    usage: dict = {}
    xobj = None
    with client.stream("POST", "/v1/chat/completions", json=body) as r:
        if r.status_code != 200:
            raise RuntimeError(f"chat -> {r.status_code}: {r.read()[:200]!r}")
        for line in r.iter_lines():
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                continue
            ev = json.loads(line[5:])
            xobj = ev.get("x_yunshu", xobj)
            usage = ev.get("usage") or usage
            for ch in ev.get("choices") or []:
                got = [
                    t.get("token", "")
                    for t in (ch.get("logprobs") or {}).get("content") or []
                ]
                if got or (ch.get("delta") or {}).get("content"):
                    last = time.monotonic()
                    first = first or last
                    stamps.append((last, len(tokens) + len(got)))
                entries = (ch.get("logprobs") or {}).get("content") or []
                if (ch.get("delta") or {}).get("content") and not entries:
                    ids_complete = False
                if got:
                    ids_complete = ids_complete and all(
                        isinstance(t.get("token_id"), int) for t in entries
                    )
                    reply_ids.extend(
                        t["token_id"]
                        for t in entries
                        if isinstance(t.get("token_id"), int)
                    )
                tokens += got
                text.append((ch.get("delta") or {}).get("content") or "")
    if first is None or last is None:
        raise RuntimeError("the stream produced no token")
    dec = (
        (len(tokens) - 1) / (last - first) if len(tokens) > 1 and last > first else 0.0
    )
    return {
        "ttft_s": first - t0,
        "t0": t0,
        "stamps": stamps,
        "decode_tps": dec,
        "tokens": tokens,
        "reply_ids": reply_ids if ids_complete and reply_ids else None,
        "prompt": "\n".join(
            str(m.get("content", "")) for m in cast("list[dict]", body["messages"])
        ),
        "text": "".join(text),
        "cached": int(
            (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        ),
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "spec": spec_counts(xobj),
    }


def always_thinks(c: dict) -> bool:
    """True for a model whose thinking is on and cannot be turned off (its template opens it, no toggle)."""
    r = (c.get("yunshu") or {}).get("reasoning") or {}
    return bool(r.get("supported") and r.get("default_enabled") and not r.get("toggle"))


def budget(c: dict, n: int) -> int:
    """A token budget that leaves room for the answer after thinking when the model cannot stop thinking."""
    return max(n, 4096) if always_thinks(c) else n
