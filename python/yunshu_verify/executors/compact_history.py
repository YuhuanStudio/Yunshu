"""``compact_history``: ``POST /v1/responses/compact`` on a long history.

A history of about ``tokens`` tokens (sized with the server's own tokenizer from a measured probe, unique per run) is served
once so its KV is warm; compacting it must give a compaction item and reuse the history's prefix cache (cached tokens at
least 80 percent of the history). When the model's window is at most ``max_window`` tokens, a history 1.3 times the window
must still compact (several passes, each under the window), and the summed input tokens exceed the window.

    [cell.responses_compact_long_history]
    kind = "compact_history"
    tokens = 20000
"""

from __future__ import annotations

import time
import uuid
from typing import Any, cast

from ..spec import Cell
from . import Ctx, Fail, Outcome, register
from . import _wire as w


def validate(cell: Cell) -> None:
    p = cell.params
    if not (isinstance(p.get("tokens"), int) and 2000 <= p["tokens"] <= 60000):
        raise ValueError(
            "compact_history needs `tokens`: an integer between 2000 and 60000"
        )
    if "max_window" in p and not (
        isinstance(p["max_window"], int) and p["max_window"] >= 4096
    ):
        raise ValueError("max_window must be an integer >= 4096")


def history(n_turns: int, tag: str) -> list[dict]:
    """User and assistant text turns of roughly 60 tokens each; the tag makes every history unique."""
    out = []
    for i in range(n_turns):
        out.append(
            {
                "role": "user",
                "content": f"[{tag}] Question {i}: what does record {i} of ledger {tag} say about the invoice number {i * 7919} and the shipment of {i * 31} crates?",
            }
        )
        out.append(
            {
                "role": "assistant",
                "content": f"Record {i} of ledger {tag}: invoice {i * 7919} was paid, shipment of {i * 31} crates left the warehouse on day {i % 28 + 1}.",
            }
        )
    out.append({"role": "user", "content": "Continue with the next record."})
    return out


def count(ctx: Ctx, msgs: list[dict]) -> tuple[int, int | None]:
    r = ctx.client.post(
        "/v1/tokenize",
        json={
            "model": ctx.vars["model"],
            "prompt": "\n".join(m["content"] for m in msgs),
        },
        timeout=600,
    )
    if r.status_code != 200:
        raise Fail(f"POST /v1/tokenize -> {r.status_code}: {r.text[:160]}")
    j = r.json()
    return int(j["count"]), j.get("max_model_len")


def sized(ctx: Ctx, target: int, tag: str) -> tuple[list[dict], int, int | None]:
    per_turn = count(ctx, history(40, tag))[0] / 40
    msgs = history(max(1, int(target / per_turn)), tag)
    n, window = count(ctx, msgs)
    return msgs, n, window


def compact(ctx: Ctx, msgs: list[dict]) -> dict:
    r = ctx.client.post(
        "/v1/responses/compact",
        json={"model": ctx.vars["model"], "input": msgs},
        timeout=3600,
    )
    if r.status_code != 200:
        raise Fail(f"POST /v1/responses/compact -> {r.status_code}: {r.text[:200]}")
    return cast("dict[str, Any]", r.json())


def run(cell: Cell, ctx: Ctx) -> Outcome | None:
    p = cell.params
    tag = f"{uuid.uuid4().hex[:8]}"
    target = int(p["tokens"])
    msgs, n, window = sized(ctx, target, f"warm{tag}")
    if not 0.75 * target < n < 1.25 * target:
        raise Fail(f"the history is {n} tokens, wanted about {target}")
    window = window or w.card(ctx).get("context_length")
    w.chat(
        ctx, {"messages": msgs, "max_tokens": 1}
    )  # served once so the history's KV is warm (a non-200 raises)
    t0 = time.monotonic()
    r = compact(ctx, msgs)
    took = time.monotonic() - t0
    cached = ((r.get("usage") or {}).get("input_tokens_details") or {}).get(
        "cached_tokens"
    ) or 0
    types = [o.get("type") for o in r.get("output") or []]
    bad = []
    if "compaction" not in types:
        bad.append(f"no compaction item in {types}")
    if cached < 0.8 * n:
        bad.append(
            f"compaction cached {cached} of {(r.get('usage') or {}).get('input_tokens')} input tokens (history {n}): the summary request is not reusing the history's prefix cache"
        )
    evidence = {
        "history_tokens": n,
        "cached_tokens": cached,
        "window": window,
        "compact_s": round(took, 1),
    }
    if window and window <= int(p.get("max_window", 40000)):
        big, nb, _ = sized(ctx, int(window * 1.3), f"big{tag}")
        if nb <= window:
            bad.append(f"the over-window history is {nb} tokens, window {window}")
        else:
            rb = compact(ctx, big)
            if not any(o.get("type") == "compaction" for o in rb.get("output") or []):
                bad.append("no compaction item for the over-window history")
            if int((rb.get("usage") or {}).get("input_tokens") or 0) <= window:
                bad.append(
                    "the over-window compaction summed no more than one window of input tokens (one call?)"
                )
            evidence["over_window"] = {
                "tokens": nb,
                "input_tokens": (rb.get("usage") or {}).get("input_tokens"),
            }
    else:
        evidence["over_window"] = "skipped: the window is above max_window or unknown"
    if bad:
        raise Fail("; ".join(bad))
    return Outcome(evidence=evidence)


register("compact_history", run, validate)
