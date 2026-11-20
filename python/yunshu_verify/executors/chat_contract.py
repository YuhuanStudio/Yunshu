"""``chat_contract``: gateway contracts of a served chat model that the engine cannot fake.

Modes: ``usage`` (token accounting: prompt_tokens equals the server's own tokenizer count of the templated prompt,
total = prompt + completion, identical requests count identically, the streamed usage chunk equals the plain one),
``n_choices`` (n=3 returns indices 0..2, the shared prompt is counted once and completions sum, sampled choices differ,
n=1 stays one well-formed choice) and ``json_mode`` (``response_format`` json_object yields one JSON object with no
prose around it, and a plain request is unaffected).
"""

from __future__ import annotations

import json
from typing import Any, cast

from ..spec import Cell
from . import Ctx, Fail, Outcome, register
from . import _wire as w

MODES = ("usage", "n_choices", "json_mode")


def validate(cell: Cell) -> None:
    if cell.params.get("mode") not in MODES:
        raise ValueError(f"chat_contract mode must be one of {MODES}")


def _post(ctx: Ctx, body: dict) -> dict:
    r = ctx.client.post(
        w.CHAT, json={"model": ctx.vars["model"], "temperature": 0, **body}, timeout=600
    )
    if r.status_code != 200:
        raise Fail(f"POST {w.CHAT} -> {r.status_code}: {r.text[:200]}")
    return cast("dict[str, Any]", r.json())


def _usage(cell: Cell, ctx: Ctx) -> Outcome:
    c = w.card(ctx)
    extra = w.thinking_off(c)
    msgs = w.messages("Name three primary colours.", system="You are terse.")
    body = {"messages": msgs, "max_tokens": w.budget(c, 24), **extra}
    a, b = _post(ctx, body), _post(ctx, body)
    ua, ub = a["usage"], b["usage"]
    bad = []
    if ua["total_tokens"] != ua["prompt_tokens"] + ua["completion_tokens"]:
        bad.append(
            f"total_tokens {ua['total_tokens']} != prompt {ua['prompt_tokens']} + completion {ua['completion_tokens']}"
        )
    if ua["prompt_tokens"] != ub["prompt_tokens"]:
        bad.append(
            f"identical requests count {ua['prompt_tokens']} and {ub['prompt_tokens']} prompt tokens"
        )
    t = ctx.client.post(
        "/v1/tokenize",
        json={
            "model": ctx.vars["model"],
            "messages": msgs,
            "add_generation_prompt": True,
            **({"chat_template_kwargs": dict(extra)} if extra else {}),
        },
        timeout=60,
    )
    if t.status_code == 200:
        n = t.json().get("count")
        if n is None:
            n = len(t.json().get("tokens") or [])
        if n and n != ua["prompt_tokens"]:
            bad.append(
                f"prompt_tokens {ua['prompt_tokens']} != the tokenizer's count {n} of the templated prompt"
            )
    s = w.chat(ctx, {**body, "stream_options": {"include_usage": True}}, stream=True)
    if s.usage and (s.usage.get("prompt_tokens"), s.usage.get("completion_tokens")) != (
        ua["prompt_tokens"],
        ua["completion_tokens"],
    ):
        bad.append(f"streamed usage {s.usage} differs from the plain usage {ua}")
    if not s.usage:
        bad.append("the stream with include_usage carried no usage chunk")
    if bad:
        raise Fail("; ".join(bad))
    return Outcome(
        evidence={
            "prompt_tokens": ua["prompt_tokens"],
            "completion_tokens": ua["completion_tokens"],
        }
    )


def _n_choices(cell: Cell, ctx: Ctx) -> Outcome:
    c = w.card(ctx)
    extra = w.thinking_off(c)
    prompt = "Write one short, original sentence about the sea."
    one = _post(
        ctx,
        {
            "messages": w.messages(prompt),
            "max_tokens": w.budget(c, 32),
            "n": 1,
            **extra,
        },
    )
    three = _post(
        ctx,
        {
            "messages": w.messages(prompt),
            "max_tokens": w.budget(c, 32),
            "n": 3,
            "temperature": 1.0,
            **extra,
        },
    )
    bad = []
    if len(one["choices"]) != 1 or one["choices"][0]["index"] != 0:
        bad.append("n=1 did not return one choice with index 0")
    ch = three["choices"]
    if [c["index"] for c in ch] != [0, 1, 2]:
        bad.append(f"n=3 indices are {[c['index'] for c in ch]}")
    if any(not c.get("finish_reason") for c in ch):
        bad.append("a choice has no finish_reason")
    if any(
        not (c["message"].get("content") or c["message"].get("reasoning_content"))
        for c in ch
    ):
        bad.append("a choice is empty")
    if len({c["message"].get("content") for c in ch}) < 2:
        bad.append("three sampled choices are identical (not independently sampled)")
    u, u1 = three["usage"], one["usage"]
    if u["prompt_tokens"] != u1["prompt_tokens"]:
        bad.append(
            f"the shared prompt is counted {u['prompt_tokens']} times-tokens against {u1['prompt_tokens']} for n=1"
        )
    if u["total_tokens"] != u["prompt_tokens"] + u["completion_tokens"]:
        bad.append("n=3 total_tokens is not prompt + summed completions")
    if bad:
        raise Fail("; ".join(bad))
    return Outcome(evidence={"completion_tokens": u["completion_tokens"]})


def _json_mode(cell: Cell, ctx: Ctx) -> Outcome:
    c = w.card(ctx)
    extra = w.thinking_off(c)
    j = _post(
        ctx,
        {
            "messages": w.messages(
                "Give a JSON object with keys name and age for a fictional person."
            ),
            "max_tokens": w.budget(c, 96),
            "response_format": {"type": "json_object"},
            **extra,
        },
    )
    text = j["choices"][0]["message"].get("content") or ""
    try:
        value = json.loads(text)
    except ValueError:
        raise Fail(
            f"json_object content is not JSON (or has prose around it): {text[:160]!r}"
        ) from None
    if not isinstance(value, dict):
        raise Fail(f"json_object content is a {type(value).__name__}, not an object")
    plain = _post(
        ctx,
        {
            "messages": w.messages("Say hello in one short sentence."),
            "max_tokens": w.budget(c, 24),
            **extra,
        },
    )
    if not (plain["choices"][0]["message"].get("content") or "").strip():
        raise Fail("a plain request next to json mode returned nothing")
    return Outcome(evidence={"keys": sorted(value)[:6]})


def run(cell: Cell, ctx: Ctx) -> Outcome:
    return {"usage": _usage, "n_choices": _n_choices, "json_mode": _json_mode}[
        cell.params["mode"]
    ](cell, ctx)


register("chat_contract", run, validate)
