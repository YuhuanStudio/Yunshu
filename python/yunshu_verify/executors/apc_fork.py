"""``apc_fork_below_tip``: how much of a long conversation's prefix cache survives an edit BELOW its tip (MS-020, step 1).

A hybrid model (GDN / recurrent state) cannot trim a checkpoint back to an arbitrary position, so a first-time edit at
position X restores the nearest lower checkpoint and re-prefills the gap. This cell measures that gap; it implements nothing.

One prompt of about ``tokens`` tokens (facts, sized with the server's own tokenizer) is sent cold (nonce-prefixed: its
``cached_tokens`` must be 0), then its exact repeat (the tip reference), then once per ``edits`` fraction the same prompt with
ONE fact rewritten at that fraction of the notes. Every edit shares exactly the text before the rewritten fact with the
cold prompt and nothing after it that the cache may reuse. Per edit the cell reports the cached-prefix tokens, how many of
them the shared prefix could at most give (``reuse_pct``), the tokens still prefilled (``gap``), TTFT, and TTFT over the cold
TTFT.

Checks (FAIL): a cold request that reports cached tokens; a non-200 / empty reply; a cached count above the shared prefix
plus ``slack_tokens`` (KV beyond the edit would be stale: a correctness defect, not a miss); with ``min_reuse_pct`` > 0, an
edit that reuses less than that share of its shared prefix (the ratchet for the ladder that step 2 would add; 0 = report only).

    [cell.apc_fork_below_tip]
    kind = "apc_fork_below_tip"
    tokens = 60000
    edits = [0.25, 0.5, 0.9]
"""

from __future__ import annotations

import uuid
from typing import Any

from ..spec import Cell
from . import Ctx, Outcome, register
from . import _wire as w
from . import long_ladder as ll
from ._client import post_ok
from .identity import facts

DEFAULT_EDITS = [0.25, 0.5, 0.9]
KNOBS = {
    "tokens": 60000,  # the prompt's size
    "decode_tokens": 8,  # a reply this short: the cell measures prefill, not decode
    "slack_tokens": 64,  # a cached count may exceed the shared prefix by this much (cache alignment, boundary tokenization)
    "min_reuse_pct": 0,  # 0: report only
    "timeout_base_s": 600.0,
    "timeout_per_ktok_s": 4.0,
}


def question() -> str:
    return "\nQuestion: which ledger volume is on shelf 1? Reply with the number alone."


def validate(cell: Cell) -> None:
    p = cell.params
    edits = p.get("edits", DEFAULT_EDITS)
    if not (
        isinstance(edits, list)
        and edits
        and all(isinstance(f, (int, float)) and 0.0 < f < 1.0 for f in edits)
    ):
        raise ValueError("edits must be a non-empty list of fractions in (0, 1)")
    if len(set(edits)) != len(edits):
        raise ValueError("edits must be unique")
    for k in KNOBS:
        if k in p and not isinstance(p[k], (int, float)):
            raise ValueError(f"{k} must be a number")
    if int(p.get("tokens", KNOBS["tokens"])) < 4096:
        raise ValueError("tokens must be at least 4096")


def fact_lines(n: int) -> list[str]:
    """The ``n`` fact sentences of ``identity.facts`` (the same text, split)."""
    body = facts(n)[len("Reference notes. ") :]
    out = body.split(" Fact ")
    return [out[0]] + [f"Fact {x}" for x in out[1:]]


def build(nonce: str, n: int, edit: int | None = None) -> tuple[str, str]:
    """(prompt, shared): the prompt with fact ``edit`` (1-based) rewritten, and the text before that fact, which every
    variant of the prompt has in common. ``edit=None``: the unedited prompt (shared is then the whole notes)."""
    lines = fact_lines(n)
    head = f"[session {nonce}] Reference notes. "
    if edit is not None:
        i = edit - 1
        # the rewritten sentence differs from the original at its first word, so nothing of it is shared
        lines[i] = (
            f"Amended entry {edit}: shelf {edit} now holds ledger volume {edit * 7 + 1003}."
        )
        shared = head + " ".join(lines[:i])
    else:
        shared = head + " ".join(lines)
    return head + " ".join(lines) + question(), shared


def edit_index(n: int, frac: float) -> int:
    return min(max(2, int(frac * n)), n - 1)


def count(ctx: Ctx, text: str) -> int:
    r = post_ok(
        ctx,
        "/v1/messages/count_tokens",
        json={
            "model": ctx.vars["model"],
            "messages": [{"role": "user", "content": text}],
        },
        timeout=600,
    )
    return int(r.json()["input_tokens"])


def size_n(ctx: Ctx, nonce: str, budget: int) -> tuple[int, int]:
    """(facts, counted tokens): the facts count corrected by the server's own tokenizer until the prompt fills ``budget``."""
    n = max(50, budget // ll.TOKENS_PER_FACT_BUDGET)
    counted = 0
    for _ in range(ll.SIZING_PASSES):
        counted = count(ctx, build(nonce, n)[0])
        if budget * 0.97 <= counted <= budget:
            break
        n = max(50, int(n * budget / max(counted, 1)))
    return n, counted


def reuse_pct(cached: int, shared_tokens: int) -> float:
    """Cached tokens as a share of what the shared prefix could give at most (capped at 100 for display)."""
    return round(100.0 * min(cached, shared_tokens) / max(shared_tokens, 1), 1)


def judge(cold: dict, rows: dict[str, dict], slack: int, min_pct: float) -> list[str]:
    """The failures of one run, from the cold row and the edit rows (pure: no server)."""
    bad = []
    if cold["cached"] != 0:
        bad.append(
            f"the cold request reported cached_tokens {cold['cached']} (not cold)"
        )
    for name, row in rows.items():
        if row["cached"] > row["shared_tokens"] + slack:
            bad.append(
                f"{name}: cached_tokens {row['cached']} exceeds the {row['shared_tokens']} tokens the edit shares with the cold prompt "
                f"(+{slack} slack): KV beyond the edit was reused"
            )
        if min_pct and row["reuse_pct"] < min_pct:
            bad.append(
                f"{name}: reused {row['reuse_pct']}% of its shared prefix (floor {min_pct}%)"
            )
    return bad


def _r(v: Any) -> Any:
    return None if v is None else round(v, 3)


def run(cell: Cell, ctx: Ctx) -> Outcome | None:
    k = {**KNOBS, **{x: cell.params[x] for x in KNOBS if x in cell.params}}
    edits = list(cell.params.get("edits", DEFAULT_EDITS))
    decode = int(k["decode_tokens"])
    card = w.card(ctx)
    nonce = uuid.uuid4().hex[:10]
    n, counted = size_n(ctx, nonce, int(k["tokens"]) - decode - 64)
    timeout = (
        float(k["timeout_base_s"]) + float(k["timeout_per_ktok_s"]) * counted / 1000
    )
    evidence: dict = {"facts": n, "prompt_tokens_counted": counted, "edits": {}}
    bad: list[str] = []

    def ask(prompt: str) -> dict:
        return ll.stream(
            ctx,
            {
                "messages": w.messages(prompt),
                "max_tokens": decode,
                **w.thinking_off(card),
            },
            timeout,
        )

    def fail(name: str, res: dict) -> Outcome:
        evidence["stopped_at"] = name
        return Outcome("FAIL", [f"{name}: {ll.verdict(res)}"], evidence=evidence)

    cold = ask(build(nonce, n)[0])
    if ll.verdict(cold) != "ok":
        return fail("cold", cold)
    evidence["cold"] = {
        "prompt_tokens": cold["prompt_tokens"],
        "cached": cold["cached"],
        "ttft_s": _r(cold["ttft"]),
    }
    tip = ask(build(nonce, n)[0])
    if ll.verdict(tip) != "ok":
        return fail("tip_repeat", tip)
    evidence["tip_repeat"] = {
        "cached": tip["cached"],
        "ttft_s": _r(tip["ttft"]),
        "ttft_vs_cold": _r(tip["ttft"] / cold["ttft"])
        if cold["ttft"] and tip["ttft"]
        else None,
    }
    metrics: list[dict] = [
        {
            "name": "ttft_cold_s",
            "value": _r(cold["ttft"]),
            "unit": "s",
            "kind": "speed",
            "ctx": counted,
            "n": 1,
        },
        {
            "name": "ttft_tip_repeat_s",
            "value": _r(tip["ttft"]),
            "unit": "s",
            "kind": "speed",
            "ctx": counted,
            "n": 1,
        },
    ]
    rows: dict[str, dict] = {}
    for frac in edits:
        name = f"edit_{round(frac * 100)}"
        at = edit_index(n, frac)
        prompt, shared = build(nonce, n, at)
        res = ask(prompt)
        if ll.verdict(res) != "ok":
            evidence["edits"][name] = {"outcome": ll.verdict(res)}
            return fail(name, res)
        shared_tokens = count(ctx, shared)
        row = {
            "fact": at,
            "shared_tokens": shared_tokens,
            "cached": res["cached"],
            "reuse_pct": reuse_pct(res["cached"], shared_tokens),
            "gap_tokens": max(res["prompt_tokens"] - res["cached"], 0),
            "prompt_tokens": res["prompt_tokens"],
            "ttft_s": _r(res["ttft"]),
            "ttft_vs_cold": _r(res["ttft"] / cold["ttft"])
            if cold["ttft"] and res["ttft"]
            else None,
        }
        rows[name] = row
        evidence["edits"][name] = row
        for label, key, unit in (
            ("cached_tokens", "cached", "tok"),
            ("reuse_pct", "reuse_pct", "%"),
            ("gap_tokens", "gap_tokens", "tok"),
            ("ttft_s", "ttft_s", "s"),
            ("ttft_vs_cold", "ttft_vs_cold", "x"),
        ):
            if row[key] is not None:
                metrics.append(
                    {
                        "name": f"{name}_{label}",
                        "value": row[key],
                        "unit": unit,
                        "kind": "speed",
                        "ctx": counted,
                        "n": 1,
                    }
                )
    bad += judge(cold, rows, int(k["slack_tokens"]), float(k["min_reuse_pct"]))
    if bad:
        return Outcome("FAIL", bad, metrics, evidence)
    return Outcome(metrics=metrics, evidence=evidence)


register("apc_fork_below_tip", run, validate)
