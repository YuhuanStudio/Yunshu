"""``probe``: deterministic engine counters from a few short cold decodes (no timing reps), read from the server's own log.

One request per prompt (``prompts`` = [{name, text | facts}]) of ``max_tokens`` tokens after a discarded warm-up. The cell keeps the
tokens/round, nodes/round, rounds and acceptance histogram the round driver logged for each request (and the stage lines of its
TTFT), joined with the client's own decode rate and TTFT (``yunshu_verify.probe.summarize``). The summary is the cell's evidence;
``yunshu-verify ab`` compares the two arms' summaries. A log with no counter line is not an error of the cell: the evidence says
so (``no_counters``) and the A/B stage decides, because an arm may legitimately print none (the engine's own lane).

    [cell.ab_probe]
    kind = "probe"
    max_tokens = 256
    prompts = [{name = "code", text = "..."}, {name = "prose", facts = 70}]
"""

from __future__ import annotations

import uuid
from pathlib import Path

from .. import probe
from ..spec import Cell
from . import Ctx, Fail, Outcome, register
from . import _wire as w
from .identity import facts


def validate(cell: Cell) -> None:
    p = cell.params
    items = p.get("prompts")
    if not (
        isinstance(items, list)
        and items
        and all(k.get("name") and (("text" in k) != ("facts" in k)) for k in items)
    ):
        raise ValueError(
            "probe needs `prompts`: a non-empty list of {name, text | facts}"
        )
    if "max_tokens" in p and not (
        isinstance(p["max_tokens"], int) and p["max_tokens"] >= 32
    ):
        raise ValueError("max_tokens must be an integer >= 32")


def run(cell: Cell, ctx: Ctx) -> Outcome | None:
    p = cell.params
    mx = int(p.get("max_tokens", 256))
    client, model = ctx.client, ctx.vars["model"]
    log = Path(ctx.vars["server_log"])
    w.timed_stream(
        client, model, "Say hello in one short sentence.", 8
    )  # warm-up: its counter line is dropped by the join
    start = log.stat().st_size if log.exists() else 0
    rows = []
    for k in p["prompts"]:
        body = (
            k["text"]
            if "text" in k
            else facts(k["facts"]) + "\nQuestion: which ledger volume is on shelf 12?"
        )
        r = w.timed_stream(
            client, model, f"[session {uuid.uuid4().hex[:12]}] {body}", mx
        )
        if len(r["tokens"]) < min(mx, 64):
            raise Fail(
                f"{k['name']}: the generation stopped after {len(r['tokens'])} tokens: no counters can be compared"
            )
        rows.append(
            {
                "part": "decode",
                "phase": "cold",
                "kind": k["name"],
                "ctx": k.get("facts") or len(body),
                "dec_tps": r["decode_tps"],
                "ttft_s": r["ttft_s"],
                "ct": len(r["tokens"]),
                "prompt_tokens": r["prompt_tokens"],
            }
        )
    with log.open("rb") as f:
        f.seek(start)
        text = f.read().decode("utf-8", "replace")
    try:
        return Outcome(evidence=probe.summarize(text, rows))
    except ValueError as exc:
        return Outcome(evidence={"no_counters": str(exc), "rows": rows})


register("probe", run, validate)
