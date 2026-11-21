"""``agentic``: teacher-forced replay of a fixed agent transcript corpus plus the grammar validity rate (M12 of the method list).

Per assistant turn of every transcript in ``corpora/agentic.json`` the model scores the gold tokens in one prompt-logprobs forward through
``/v1/chat/completions`` (the engine's own chat template and tools); the gold span comes from two ``/v1/tokenize`` renderings (see
``agentic.gold_span``). The grammar cases force or require a tool call under greedy decoding and count the share whose call has a declared
name and arguments that satisfy the schema. In an A/B arm session the per-token numbers go to the capture sink and ``yunshu-verify ab``
compares the arms; alone the cell needs every gold token scored and a grammar validity of 1.0 for the forced cases.

    [cell.ab_agentic]
    kind = "agentic"
    topk = 10
"""

from __future__ import annotations

from .. import agentic
from ..spec import Cell
from . import Ctx, Fail, Outcome, register
from . import _wire as w
from .tool_parse import check_calls


def validate(cell: Cell) -> None:
    k = cell.params.get("topk", 10)
    if not (isinstance(k, int) and 1 <= k <= 50):
        raise ValueError("topk is an integer in 1..50")


def _render(
    ctx: Ctx, msgs: list[dict], tools: list[dict], gen: bool, kw: dict
) -> list[int]:
    j = w.post(
        ctx,
        "/v1/tokenize",
        {
            "messages": msgs,
            "tools": tools,
            "add_generation_prompt": gen,
            "chat_template_kwargs": kw,
        },
    )
    ids = j.get("tokens")
    if not (isinstance(ids, list) and ids and all(isinstance(i, int) for i in ids)):
        raise Fail(f"/v1/tokenize returned no token ids: {str(j)[:160]}")
    return ids


def score_transcripts(ctx: Ctx, corpus: dict, topk: int) -> dict:
    kw = w.thinking_off(w.card(ctx))
    out: dict = {}
    for tr in corpus["transcripts"]:
        msgs = tr["messages"]
        for i in agentic.turns(msgs):
            key = f"{tr['name']}#{i}"
            prefix = _render(ctx, msgs[:i], corpus["tools"], True, kw)
            full = _render(ctx, msgs[: i + 1], corpus["tools"], False, kw)
            try:
                s, e = agentic.gold_span(prefix, full)
            except ValueError as exc:
                raise Fail(f"{key}: {exc}") from exc
            tail = [
                {"role": "user", "content": "Continue."}
            ]  # a trailing assistant message is served as a prefill; a user turn after the gold turn leaves its logprobs unchanged
            ext = _render(ctx, [*msgs[: i + 1], *tail], corpus["tools"], True, kw)
            if ext[: len(full)] != full:
                raise Fail(
                    f"{key}: the template renders the gold turn differently once a user turn follows it"
                )
            j = w.post(
                ctx,
                w.CHAT,
                {
                    "model": ctx.vars["model"],
                    "messages": [*msgs[: i + 1], *tail],
                    "tools": corpus["tools"],
                    "max_tokens": 1,
                    "temperature": 0,
                    "prompt_logprobs": topk,
                    **({"chat_template_kwargs": kw} if kw else {}),
                },
            )
            rows = (j.get("choices") or [{}])[0].get("prompt_logprobs")
            if not rows:
                raise Fail(f"{key}: the chat response carried no prompt_logprobs")
            if len(rows) != len(ext):
                raise Fail(
                    f"{key}: {len(rows)} prompt_logprobs rows for a {len(ext)}-token prompt"
                )
            try:
                t = agentic.score_turn(rows, ext, s, e)
            except ValueError as exc:
                raise Fail(f"{key}: {exc}") from exc
            t["kind"] = "tool_call" if agentic.is_tool_turn(msgs[i]) else "text"
            out[key] = t
    return out


def grammar_valid(ctx: Ctx, corpus: dict) -> tuple[float, list[str]]:
    c = w.card(ctx)
    bad: list[str] = []
    cases = corpus["grammar"]
    ok = 0
    for case in cases:
        g = w.chat(
            ctx,
            {
                "messages": w.messages(case["prompt"]),
                "tools": corpus["tools"],
                "tool_choice": case["tool_choice"],
                "max_tokens": 400,
                **w.thinking_off(c),
            },
        )
        problems = check_calls(g, corpus["tools"], 1, case["name"])
        ok += not problems
        bad += problems
    return ok / len(cases), bad


def run(cell: Cell, ctx: Ctx) -> Outcome | None:
    c = w.card(ctx)
    if not ((c.get("yunshu") or {}).get("tools") or {}).get("supported"):
        return Outcome("N/A", ["card declares no tool support"])
    corpus = agentic.load_corpus()
    out: dict = {
        "turns": score_transcripts(ctx, corpus, int(cell.params.get("topk", 10)))
    }
    rate, bad = grammar_valid(ctx, corpus)
    out["grammar_valid"] = rate
    out["grammar_problems"] = bad
    sink = ctx.notes.get("ab_sink")
    if sink:
        sink(cell.id, out)
    elif bad:
        raise Fail("; ".join(bad))
    return Outcome(
        evidence={"turns": len(out["turns"]), "grammar_valid": rate, "problems": bad}
    )


register("agentic", run, validate)
