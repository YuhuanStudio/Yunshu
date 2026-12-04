"""``reasoning_split``: the content / reasoning_content split of a served model, checked against evidence the server's
own splitter did not produce.

Cases (a model without a thinking toggle skips ``off``): ``budget`` (a thinking budget forces the closing marker, so
the split point is always exercised), ``default`` (thinking on, shortest effort the template offers) and ``off``
(thinking disabled: reasoning must be empty). For a card that claims no reasoning, reasoning must stay empty.

Independent evidence, none of it the server's reasoning parser:
  * conservation: ``/v1/completions`` returns the same generation with the markers dropped, so reasoning + content
    must equal that text (whitespace aside): nothing lost, duplicated or leaked at the split;
  * boundary: ``usage.completion_tokens_details.reasoning_tokens`` is counted by the engine per token, so the token
    count of the reasoning text (``/v1/tokenize``) must match it;
  * natural close: when the model closed its thinking by itself, ``/v1/completions`` with ``stop=["</think>"]``
    returns exactly the reasoning text;
  * the same split over the streamed chat, Anthropic ``thinking`` blocks and Responses ``reasoning`` items.

    [cell.reasoning_split_oracle]
    kind = "reasoning_split"
    prompt = "What is 17 plus 25? Reply with just the number."
    max_tokens = 512    # default case; budget = 24 is the budget case's thinking_budget
"""

from __future__ import annotations

import re
from typing import Any, cast

from ..spec import Cell
from . import Ctx, Fail, Outcome, register
from . import _wire as w

MARKERS = re.compile(r"</?think\s*/?>|</?end_think>|</?start_think>")
_WS = re.compile(r"\s+")


def validate(cell: Cell) -> None:
    p = cell.params
    if not isinstance(p.get("prompt"), str) or not p["prompt"]:
        raise ValueError("reasoning_split needs a `prompt`")
    for k in ("max_tokens", "budget", "sampled_rows"):
        if k in p and (
            not isinstance(p[k], int) or p[k] < (0 if k == "sampled_rows" else 1)
        ):
            raise ValueError(f"{k} must be a positive integer")


def norm(s: str) -> str:
    return _WS.sub("", s)


def check_split(g: w.Gen, label: str, *, claimed: bool) -> list[str]:
    """Problems with one generation's split that need no other request (pure; unit-tested with negative controls)."""
    bad = []
    if MARKERS.search(g.content):
        bad.append(f"{label}: a thinking marker leaked into content")
    if MARKERS.search(g.reasoning):
        bad.append(f"{label}: a thinking marker leaked into reasoning_content")
    if not claimed:
        if g.reasoning.strip():
            bad.append(
                f"{label}: the card claims no reasoning but reasoning_content is not empty"
            )
        if g.reasoning_tokens:
            bad.append(
                f"{label}: the card claims no reasoning but usage reports {g.reasoning_tokens} reasoning tokens"
            )
    ct = int(g.usage.get("completion_tokens") or 0)
    if g.reasoning_tokens > ct:
        bad.append(
            f"{label}: reasoning_tokens {g.reasoning_tokens} exceed completion_tokens {ct}"
        )
    if g.reasoning.strip() and not g.reasoning_tokens:
        bad.append(
            f"{label}: reasoning_content present but usage reports no reasoning tokens"
        )
    if g.reasoning_tokens and not g.reasoning.strip():
        bad.append(
            f"{label}: usage reports {g.reasoning_tokens} reasoning tokens but reasoning_content is empty"
        )
    if ct and g.reasoning_tokens == ct and g.content.strip():
        bad.append(
            f"{label}: every generated token is reasoning yet content is not empty"
        )
    return bad


def check_conservation(g: w.Gen, raw: str, label: str) -> list[str]:
    if norm(g.reasoning) + norm(g.content) != norm(raw):
        return [f"{label}: reasoning + content differ from the markerless generation of /v1/completions "
                f"(reasoning {len(g.reasoning)} + content {len(g.content)} chars vs {len(raw)})"]  # fmt: skip
    return []


def check_boundary(g: w.Gen, tokenized: int, label: str) -> list[str]:
    slack = 4 + g.reasoning_tokens // 50
    if abs(tokenized - g.reasoning_tokens) > slack:
        return [
            f"{label}: reasoning_content is {tokenized} tokens but usage counts {g.reasoning_tokens} reasoning tokens (slack {slack})"
        ]
    return []


def _norm_eq(a: str, b: str) -> bool:
    return a.strip() == b.strip()


def run(cell: Cell, ctx: Ctx) -> Outcome | None:
    p = cell.params
    c = w.card(ctx)
    ycard = c.get("yunshu") or {}
    rcard = ycard.get("reasoning") or {}
    claimed = bool(rcard.get("supported"))
    levels = rcard.get("effort_levels") or []
    prompt, budget, mx = (
        (p.get("prompt_by_model") or {}).get(w.model_key(ctx)) or p["prompt"],
        int(p.get("budget", 24)),
        int(
            (p.get("max_tokens_by_model") or {}).get(w.model_key(ctx))
            or p.get("max_tokens", 512)
        ),
    )
    msgs = w.messages(prompt)
    bad: list[str] = []
    ev: dict = {"claimed": claimed}

    def tokenize(text: str) -> int:
        return len(
            w.post(
                ctx, "/v1/tokenize", {"model": ctx.vars["model"], "prompt": text}
            ).get("tokens")
            or []
        )

    def template(kw: dict) -> str:
        return cast("str", w.post(ctx, "/v1/apply-template", {"model": ctx.vars["model"], "messages": msgs,
                      **({"chat_template_kwargs": kw} if kw else {})})["prompt"])  # fmt: skip

    def raw(kw: dict, **extra) -> tuple[str, str | None]:
        j = w.post(
            ctx,
            "/v1/completions",
            {
                "model": ctx.vars["model"],
                "prompt": template(kw),
                "temperature": 0,
                **kw,
                **extra,
            },
        )
        ch = j["choices"][0]
        return ch.get("text") or "", ch.get("finish_reason")

    cases: dict[str, Any] = {}
    if claimed:
        # thinking is asked for explicitly: a model whose engine default differs from its template's (gemma-4 is off) must
        # still be judged on the prompt it was actually given
        on = {"enable_thinking": True} if rcard.get("toggle") else {}
        cases["budget"] = {
            **on,
            "thinking_budget": budget,
            "max_tokens": max(160, 4 * budget),
        }
        cases["default"] = {
            **on,
            "max_tokens": mx,
            **({"reasoning_effort": "low"} if "low" in levels else {}),
        }
        cases["off"] = (
            {**w.thinking_off(c), "max_tokens": 64} if w.thinking_off(c) else None
        )
        cases = {k: v for k, v in cases.items() if v}
    else:
        cases["plain"] = {"max_tokens": 64}

    gens: dict[str, w.Gen] = {}
    for name, req in cases.items():
        g = w.chat(ctx, {"messages": msgs, **req})
        gens[name] = g
        label = name
        bad += check_split(g, label, claimed=claimed)
        kw = {
            k: v
            for k, v in req.items()
            if k in ("enable_thinking", "thinking_budget", "reasoning_effort")
        }
        text, _ = raw(kw, max_tokens=req["max_tokens"])
        bad += check_conservation(g, text, label)
        if claimed and g.reasoning.strip():
            bad += check_boundary(g, tokenize(g.reasoning), label)
        info: dict[str, Any] = {"reasoning_chars": len(g.reasoning), "content_chars": len(g.content), "reasoning_tokens": g.reasoning_tokens,
                "finish": g.finish, "oracle": "conservation+boundary"}  # fmt: skip
        if claimed and name != "off":
            stop_text, _ = raw(kw, max_tokens=req["max_tokens"], stop=["</think>"])
            if (
                norm(stop_text) != norm(text)
                and norm(text).startswith(norm(stop_text))
                and g.content.strip()
            ):
                info["oracle"] += (
                    "+natural-close"  # the stop string fired: the text before it is the model's own reasoning
                )
                if not _norm_eq(stop_text, g.reasoning):
                    bad.append(
                        f"{label}: reasoning_content differs from the generation up to </think> (/v1/completions stop)"
                    )
        if claimed and name == "off" and (g.reasoning.strip() or g.reasoning_tokens):
            bad.append("off: thinking is disabled but reasoning was produced")
        if claimed and name == "off" and not g.content.strip():
            bad.append("off: thinking is disabled and the answer is empty")
        if name == "budget":
            if g.reasoning_tokens > budget + 8:
                bad.append(
                    f"budget: {g.reasoning_tokens} reasoning tokens exceed thinking_budget {budget} (+8 for the closing marker)"
                )
            if not g.content.strip():
                bad.append("budget: the forced close produced no answer")
            s = w.chat(ctx, {"messages": msgs, **req}, stream=True)
            if not (
                _norm_eq(s.reasoning, g.reasoning) and _norm_eq(s.content, g.content)
            ):
                bad.append(
                    "budget: the streamed split differs from the non-streamed split"
                )
            bad += _other_apis(
                ctx, prompt, budget, req["max_tokens"], g, req.get("enable_thinking")
            )
        ev.setdefault("cases", {})[name] = info
    rows = int(p.get("sampled_rows", 3))
    if claimed and rows and "budget" in cases:
        bad += sampled_rows(ctx, msgs, cases["budget"], rows, ev)
    if claimed and not any(g.reasoning.strip() for g in gens.values()):
        bad.append("the card claims reasoning but no case produced reasoning_content")
    if bad:
        raise Fail("; ".join(bad))
    return Outcome(evidence=ev)


def check_rows(
    solo: list[w.Gen], conc: list[w.Gen], *, claimed: bool = True
) -> list[str]:
    """Pure: seeded sampled rows keep their split when they share a batch (each row equals its solo run, no leaks)."""
    bad = []
    for i, (a, b) in enumerate(zip(solo, conc, strict=True)):
        bad += check_split(b, f"sampled row {i} (concurrent)", claimed=claimed)
        if not (_norm_eq(a.reasoning, b.reasoning) and _norm_eq(a.content, b.content)):
            bad.append(
                f"sampled row {i}: the split differs between its solo and concurrent run"
            )
    return bad


def sampled_rows(ctx: Ctx, msgs: list, req: dict, rows: int, ev: dict) -> list[str]:
    """temperature > 0 with a per-row seed, a thinking budget so the split point is hit: solo vs the same rows at once."""
    import concurrent.futures as cf

    def one(i: int) -> w.Gen:
        return w.chat(
            ctx, {"messages": msgs, **req, "temperature": 0.8, "seed": 100 + i}
        )

    solo = [one(i) for i in range(rows)]
    with cf.ThreadPoolExecutor(max_workers=rows) as pool:
        conc = list(pool.map(one, range(rows)))
    ev["sampled_rows"] = {
        "rows": rows,
        "reasoning_tokens": [g.reasoning_tokens for g in conc],
    }
    return check_rows(solo, conc)


def _other_apis(
    ctx: Ctx, prompt: str, budget: int, mx: int, g: w.Gen, thinking: bool | None
) -> list[str]:
    """Anthropic thinking blocks and Responses reasoning items must carry the same split as the chat."""
    bad = []
    mid = ctx.vars["model"]
    a = w.post(ctx, "/v1/messages", {"model": mid, "max_tokens": mx, "temperature": 0, "messages": w.messages(prompt),
                                     "thinking": {"type": "enabled", "budget_tokens": budget}})  # fmt: skip
    think = "".join(
        b.get("thinking", "")
        for b in a.get("content", [])
        if b.get("type") == "thinking"
    )
    text = "".join(
        b.get("text", "") for b in a.get("content", []) if b.get("type") == "text"
    )
    if not (_norm_eq(think, g.reasoning) and _norm_eq(text, g.content)):
        bad.append(
            "budget: the Anthropic thinking block / text differ from the chat split"
        )
    r = w.post(ctx, "/v1/responses", {"model": mid, "input": prompt, "max_output_tokens": mx, "temperature": 0, "thinking_budget": budget,
                                      **({"enable_thinking": thinking} if thinking is not None else {})})  # fmt: skip
    rs = "".join(
        s.get("text", "")
        for it in r.get("output", [])
        if it.get("type") == "reasoning"
        for s in it.get("summary", [])
    )
    ms = "".join(
        x.get("text", "")
        for it in r.get("output", [])
        if it.get("type") == "message"
        for x in it.get("content", [])
    )
    if not (_norm_eq(rs, g.reasoning) and _norm_eq(ms, g.content)):
        bad.append(
            "budget: the Responses reasoning item / message differ from the chat split"
        )
    return bad


register("reasoning_split", run, validate)
