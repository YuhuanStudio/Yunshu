"""``needle``: retrieval of one fact from a long context, scored per item (the long-context accuracy of ``yunshu-verify ab``).

A context of ``facts`` reference notes (about 14 tokens each: 2300 = 32K, 9200 = 128K) is followed by a question for one shelf; the
answer is that shelf's ledger volume (``shelf * 7 + 3``) and an item is correct when the reply contains it. ``items`` shelves are
asked per context, spread over the whole context, each as its own cold request (a nonce prefix). In an A/B arm the per-item
booleans go to the capture sink and the arms are compared by ``yunshu-verify ab`` (net difference of correct items within an
allowance); outside an A/B run the cell passes when every item is correct.

    [cell.ab_needle]
    kind = "needle"
    facts = [2300, 9200]
    items = 4
"""

from __future__ import annotations

import uuid

from ..spec import Cell
from . import Ctx, Fail, Outcome, register
from . import _wire as w
from ._ladder import model_window
from .identity import facts

TOKENS_PER_FACT = 14  # the identity.facts notes (see the module docstring)
REPLY_MARGIN = 256  # the question, the reply and the chat template


def validate(cell: Cell) -> None:
    p = cell.params
    if not (
        isinstance(p.get("facts"), list)
        and p["facts"]
        and all(isinstance(x, int) and x >= 50 for x in p["facts"])
    ):
        raise ValueError("needle needs `facts`: a non-empty list of integers >= 50")
    if "items" in p and not (isinstance(p["items"], int) and 1 <= p["items"] <= 32):
        raise ValueError("items must be an integer between 1 and 32")


def prompt_tokens(ctx: Ctx, body: str, n_facts: int) -> int:
    """The served tokenizer's count of the context (its own notes count 14 tokens in Qwen's, about 23 in Gemma's); the 14-token estimate
    when the server cannot count."""
    try:
        r = ctx.client.post(
            "/v1/messages/count_tokens",
            json={
                "model": ctx.vars["model"],
                "messages": [{"role": "user", "content": body}],
            },
            timeout=600,
        )
        if r.status_code == 200:
            return int(r.json()["input_tokens"])
    except Exception:  # noqa: BLE001 - the estimate below is the fallback, never a failure of the cell
        pass
    return n_facts * TOKENS_PER_FACT


def shelves(n_facts: int, items: int) -> list[int]:
    """Shelf numbers spread evenly over 1..n_facts (the first and the last included)."""
    if items == 1:
        return [max(1, n_facts // 2)]
    return sorted({1 + round(i * (n_facts - 1) / (items - 1)) for i in range(items)})


def run(cell: Cell, ctx: Ctx) -> Outcome | None:
    p = cell.params
    items = int(p.get("items", 4))
    extra = w.thinking_off(w.card(ctx))
    got: dict[str, dict[str, bool]] = {}
    window = model_window(ctx)
    for n in p["facts"]:
        body = facts(n)
        if window is not None and prompt_tokens(ctx, body, n) + REPLY_MARGIN > window:
            continue  # never send a prompt over the model's own window (gemma-3-1b: 32K, 53K tokens sent -> HTTP 400 on the base arm)
        res = {}
        for s in shelves(n, items):
            prompt = f"[session {uuid.uuid4().hex[:12]}] {body}\nQuestion: which ledger volume is on shelf {s}? Answer with just the number."
            g = w.chat(ctx, {"messages": w.messages(prompt), "max_tokens": 24, **extra})
            res[f"shelf{s}"] = str(s * 7 + 3) in g.content
        got[f"ctx{n}"] = res
    if not got:
        return None  # every context is above the model's window: not applicable, not a failure
    sink = ctx.notes.get("ab_sink")
    if sink:
        sink(cell.id, got)
        return Outcome(
            evidence={
                "items": sum(len(v) for v in got.values()),
                "correct": sum(sum(v.values()) for v in got.values()),
            }
        )
    wrong = [f"{c}/{i}" for c, v in got.items() for i, ok in v.items() if not ok]
    if wrong:
        raise Fail(f"the reply lacked the ledger volume for {wrong}")
    return Outcome(evidence={"items": sum(len(v) for v in got.values())})


register("needle", run, validate)
