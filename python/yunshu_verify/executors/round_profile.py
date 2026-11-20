"""``round_profile``: the round driver's own profile of a long greedy decode, read from the server log (candidate only, diagnostic).

The arm session of ``yunshu-verify ab --suite round_profile`` starts the server with the Metal trace interposer and one of two
profile modes (``ctx.notes["round_profile_mode"]``): ``gaps`` (the normal timeline: GPU idle and host time per round and
segment) or ``stages`` (synchronized per-stage sums and the dispatch census). The cell sends one long decode per context size
and parses what the server logged for it. PASS means complete evidence, never a speed or identity win; a log without the
records is FAIL. The evidence rules are the old harness's ``round_profile_evidence``.

    [cell.ab_round_profile]
    kind = "round_profile"
    facts = [70, 2300]
    max_tokens = 768
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

from ..spec import Cell
from . import Ctx, Fail, Outcome, register
from . import _wire as w
from .identity import facts

MODES = ("gaps", "stages")
IDLE = "GPU idle by host segment (ms/round, gaps > 20 us): "
HOST = "Host time by segment (ms/round): "


def validate(cell: Cell) -> None:
    p = cell.params
    if not (
        isinstance(p.get("facts"), list)
        and p["facts"]
        and all(isinstance(x, int) and x >= 10 for x in p["facts"])
    ):
        raise ValueError(
            "round_profile needs `facts`: a non-empty list of integers >= 10"
        )
    if "max_tokens" in p and not (
        isinstance(p["max_tokens"], int) and p["max_tokens"] >= 128
    ):
        raise ValueError(
            "max_tokens must be an integer >= 128 (a steady window needs many rounds)"
        )


def evidence(text: str, mode: str) -> dict:
    """Fail closed: synchronized stage sums and normal timeline gaps are distinct evidence; missing records raise ValueError."""
    if mode == "stages":
        records = [
            json.loads(line.split("YUNSHU_LAYER2 ", 1)[1])
            for line in text.splitlines()
            if "YUNSHU_LAYER2 " in line
        ]
        records = [r for r in records if r.get("rounds", 0) >= 10]
        if not records or any(not r.get("dispatches_per_round") for r in records):
            raise ValueError("missing stage dispatch census")
        return {"synchronized_stage_records": records}
    idle: list[Any] = []
    host: list[Any] = []
    for line in text.splitlines():
        for marker, dest in ((IDLE, idle), (HOST, host)):
            if marker in line:
                dest.append(ast.literal_eval(line.split(marker, 1)[1]))
    if (
        not idle
        or not host
        or not any(k.startswith(("dflash.", "mtp.", "plain.")) for r in idle for k in r)
    ):
        raise ValueError("missing normal timeline host-gap evidence")
    return {"idle_ms_per_round": idle, "host_ms_per_round": host}


def run(cell: Cell, ctx: Ctx) -> Outcome | None:
    mode = ctx.notes.get("round_profile_mode", "gaps")
    if mode not in MODES:
        raise Fail(f"round_profile_mode {mode!r} is not one of {MODES}")
    log = Path(ctx.vars["server_log"])
    mx = int(cell.params.get("max_tokens", 768))
    ev: dict = {"mode": mode, "diagnostic_only": True, "candidate_only": True}
    bad = []
    for n in cell.params["facts"]:
        start = log.stat().st_size if log.exists() else 0
        prompt = (
            f"[session {ctx.vars.get('nonce', 'x')} {n}] "
            + facts(n)
            + "\nWrite a long, detailed story that uses many of the ledger volumes above. Do not stop early."
        )
        g = w.chat(
            ctx,
            {
                "messages": w.messages(prompt),
                "max_tokens": mx,
                **w.thinking_off(w.card(ctx)),
            },
        )
        if not g.usage:
            bad.append(f"{n} facts: the reply carried no usage")
        with log.open("rb") as f:
            f.seek(start)
            text = f.read().decode("utf-8", "replace")
        try:
            ev[f"facts_{n}"] = evidence(text, mode)
        except (ValueError, SyntaxError) as exc:
            bad.append(f"{n} facts, {mode}: {exc}")
    if bad:
        raise Fail("; ".join(bad))
    return Outcome(evidence=ev, metrics=[])


register("round_profile", run, validate)
