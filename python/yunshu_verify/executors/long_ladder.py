"""``long_ladder``: recall, speed and memory at each rung of a long-context ladder, in one loaded session.

Rungs are total context sizes (``rungs``, tokens, ascending: 65536 = 64K ... 1048576 = 1M). Each rung that fits the served
model's declared window (the card's ``yunshu.context.effective``, else its ``length``, else the catalog or the checkpoint
config) is sized with the server's own tokenizer (``/v1/messages/count_tokens``) to a prompt that leaves room for the reply:
prompt = rung - decode tokens - 64. A rung above the window is N/A by the card and says so.

Each runnable rung sends two requests with the same prompt, a nonce-prefixed cold one and a repeat (warm):

* the cold request must report ``cached_tokens == 0``; the warm one must report more than 0 when the card claims a prefix
  cache; both report TTFT and a decode rate over a 160-token reply (the second decode sample gives the noise, half the range
  over the median; the TTFT samples are one per regime, so their noise is stated as n=1);
* the recall: the reply's first integer must be the ledger volume of the shelf asked for (wrong, or no number, FAILs the rung);
* the rung is a reply or the engine's memory refusal (``memory_ladder.classify``); a 5xx, an empty reply or a non-memory 4xx
  FAILS it, a dropped connection is a crash (the ladder stops), and a client timeout is its own reason (the ladder stops, it
  is not a crash).

Memory is read from ``/v1/yunshu/memory`` before and after each rung (Metal peak, footprint). After the ladder the engine
idles and the owner ledger is checked as ``memory_ladder`` does (unowned census, ``other`` growth, active and cache slack,
and a follow-up request). A FAIL keeps its rung rows and idle fields as evidence.

    [cell.long_ladder_64k_1m]
    kind = "long_ladder"
    rungs = [65536, 131072, 262144, 524288, 1048576]
"""

from __future__ import annotations

import contextlib
import json
import re
import time
import uuid
from typing import Any

import httpx

from ..spec import Cell
from . import Ctx, Outcome, register
from . import _wire as w
from . import memory_ladder as ml
from ._client import post_ok
from ._ladder import model_window, plan_rungs
from .identity import facts

GIB = 1 << 30
DEFAULT_RUNGS = [65536, 131072, 262144, 524288, 1048576]
TOKENS_PER_FACT_BUDGET = 16  # sizing starts here; the server's own count corrects it
SIZING_PASSES = 6
KNOBS = {
    "decode_tokens": 160,  # the reply length of every request (decode rate is measured over it)
    "recall_tokens": 0,  # reply room beyond decode_tokens (the long-context cells set 768): room for a model that explains the pattern before it names the volume (a reply cut off at decode_tokens read as a recall miss: Qwen4 at 64K, run 20261205-042322-56922c72)
    "idle_s": None,  # None: the engine's idle trim + 5 s (ml.idle_wait)
    "unowned_gib": 1.0,
    "idle_slack_gib": 1.5,
    "cache_slack_gib": 4.0,
    "timeout_base_s": 600.0,  # per request: base + timeout_per_ktok per 1K prompt tokens
    "timeout_per_ktok_s": 4.0,
    "min_fill": 0.9,  # the sized prompt must count at least this share of the rung's prompt budget
}
NUMBER = re.compile(r"\s*(\d+)")


def recall_number(text: str, want: int) -> int | None:
    """The integer a reply names as the answer: ``want`` when the reply says it anywhere (a model may preface the number with a
    sentence), else the reply's first integer, None when it has none."""
    found = [int(m) for m in re.findall(r"\d+", text)]
    if want in found:
        return want
    return found[0] if found else None


def validate(cell: Cell) -> None:
    p = cell.params
    r = p.get("rungs", DEFAULT_RUNGS)
    if not (
        isinstance(r, list) and r and all(isinstance(x, int) and x >= 4096 for x in r)
    ):
        raise ValueError("rungs must be a non-empty list of token counts >= 4096")
    if r != sorted(set(r)):
        raise ValueError("rungs must be ascending and unique")
    for k in KNOBS:
        if k in p and not isinstance(p[k], (int, float)):
            raise ValueError(f"{k} must be a number")


def declared_window(ctx: Ctx, card: dict) -> tuple[int | None, str]:
    """The window the card declares: ``yunshu.context.effective`` (the engine applies no tighter cap), else ``length``."""
    c = (card.get("yunshu") or {}).get("context") or {}
    for key in ("effective", "length"):
        if isinstance(c.get(key), int) and c[key] > 0:
            return c[key], f"card context.{key}"
    w0 = model_window(ctx)
    return (w0, "catalog or checkpoint config") if w0 else (None, "none declared")


def plan(rungs: list[int], window: int | None, total_gib: float | None):
    """(run, skipped): the rung itself must fit the declared window."""
    return plan_rungs(rungs, window, total_gib)


def prompt_budget(rung: int, decode: int) -> int:
    """The prompt's share of a rung: the rung holds the prompt, the reply and a template margin."""
    return rung - decode - 64


def question(shelf: int) -> str:
    return (
        f"\nQuestion: which ledger volume is on shelf {shelf}? Reply with the number alone on the first line, "
        "then count from 1 to 80, one number per line."
    )


def size_prompt(ctx: Ctx, nonce: str, budget: int) -> tuple[str, int, int]:
    """(prompt, tokens, shelf): the facts count is corrected by the server's own count until the prompt fills the budget.
    The asked shelf sits two thirds of the way down the notes, so the answer is deep in the context."""
    n = max(50, budget // TOKENS_PER_FACT_BUDGET)
    count = 0
    for _ in range(SIZING_PASSES):
        shelf = max(1, 2 * n // 3)
        prompt = f"[session {nonce}] " + facts(n) + question(shelf)
        r = post_ok(
            ctx,
            "/v1/messages/count_tokens",
            json={
                "model": ctx.vars["model"],
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=600,
        )
        count = int(r.json()["input_tokens"])
        if count <= budget and count >= budget * 0.97:
            break
        n = max(50, int(n * budget / max(count, 1)))
    return prompt, count, shelf


def stream(ctx: Ctx, body: dict, timeout: float) -> dict:
    """One streamed request: status, reply text, error body, TTFT and decode timing. A transport failure is a status of None;
    a client timeout is ``timeout = True``."""
    out: dict[str, Any] = {
        "status": None,
        "text": "",
        "err": None,
        "ttft": None,
        "decode_tps": None,
        "completion": 0,
        "cached": 0,
        "prompt_tokens": 0,
        "timeout": False,
    }
    body = {
        "model": ctx.vars["model"],
        "temperature": 0,
        **body,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t0 = time.monotonic()
    first: Any = None
    last: Any = None
    try:
        with ctx.client.stream("POST", w.CHAT, json=body, timeout=timeout) as r:
            out["status"] = r.status_code
            if r.status_code != 200:
                raw = r.read().decode("utf-8", "replace")
                out["text"] = raw
                with contextlib.suppress(ValueError):
                    out["err"] = json.loads(raw)
                return out
            for line in r.iter_lines():
                if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                    continue
                ev = json.loads(line[5:])
                if "error" in ev:
                    out["err"] = ev
                usage = ev.get("usage") or {}
                if usage:
                    out["completion"] = int(
                        usage.get("completion_tokens") or out["completion"]
                    )
                    out["prompt_tokens"] = int(
                        usage.get("prompt_tokens") or out["prompt_tokens"]
                    )
                    out["cached"] = int(
                        (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
                        or 0
                    )
                for ch in ev.get("choices") or []:
                    d = ch.get("delta") or {}
                    piece = (d.get("content") or "") + (
                        d.get("reasoning_content") or ""
                    )
                    if piece:
                        last = time.monotonic()
                        first = first or last
                        out["text"] += piece
    except httpx.TimeoutException:
        out["timeout"] = True
        out["status"] = None
        return out
    except httpx.TransportError:
        out["status"] = None
        return out
    if first is not None:
        out["ttft"] = first - t0
        if out["completion"] > 1 and last > first:
            out["decode_tps"] = (out["completion"] - 1) / (last - first)
    return out


def verdict(res: dict) -> str:
    """'ok', 'refusal' or the failure reason of one streamed reply."""
    if res["timeout"]:
        return "client timeout: the request outlived its time budget"
    if res["status"] is None:
        return "no answer: the server dropped the connection (crash)"
    err = res["err"]
    if err is not None or res["status"] >= 400:
        shown = json.dumps(err) if err is not None else res["text"]
        if res["status"] >= 500:
            return f"HTTP {res['status']} instead of a memory refusal: {shown[:160]}"
        if ml.classify(res["status"], res["text"], err) == "refusal":
            return "refusal"
        return f"HTTP {res['status']} that does not name memory: {shown[:160]}"
    if not res["text"].strip():
        return "HTTP 200 with an empty reply"
    return "ok"


def recall_unjudged(ceilings: dict | None, model: str, rung: int) -> bool:
    """True when the spec's measured recall ceiling for this model is below the rung (recall there is not a pass/fail rule)."""
    known = ceilings or {}
    return model in known and rung > int(known[model])


def noise_pct(a: float | None, b: float | None) -> float | None:
    """Half the range over the median of two same-regime samples, in percent."""
    if a is None or b is None or (a + b) == 0:
        return None
    return round(100 * abs(a - b) / 2 / ((a + b) / 2), 1)


def run(cell: Cell, ctx: Ctx) -> Outcome | None:
    k = {**KNOBS, **{x: cell.params[x] for x in KNOBS if x in cell.params}}
    decode = max(
        int(k["decode_tokens"]), int(k["recall_tokens"])
    )  # the reply room of every request: the prompt budget leaves it
    card = w.card(ctx)
    claims = bool(
        ((card.get("yunshu") or {}).get("prefix_cache") or {}).get("supported")
    )
    window, window_src = declared_window(ctx, card)
    base = ml.settled_snapshot(
        ctx,
        ml.idle_wait(k),
        {
            "messages": w.messages("Reply with one word: ok."),
            "max_tokens": 8,
            **w.thinking_off(card),
        },
    )  # measured like the idle snapshot: see ml.settled_snapshot
    rungs, skipped = plan(
        list(cell.params.get("rungs", DEFAULT_RUNGS)), window, base["total_gib"]
    )
    evidence: dict = {
        "window": window,
        "window_source": window_src,
        "rungs": {},
        "skipped": [f"{r}: {why}" for r, why in skipped],
    }
    if not rungs:
        return Outcome(
            "N/A", [f"no rung fits: {evidence['skipped']}"], evidence=evidence
        )
    bad: list[str] = []
    metrics: list[dict] = []
    nonce = uuid.uuid4().hex[:10]
    stop = False
    for rung in rungs:
        budget = prompt_budget(rung, decode)
        prompt, counted, shelf = size_prompt(ctx, f"{nonce}-{rung}", budget)
        row: dict = {"prompt_tokens_counted": counted, "prompt_budget": budget}
        if counted < budget * float(k["min_fill"]):
            bad.append(
                f"rung {rung}: sized prompt counts {counted} tokens, under {k['min_fill']:.0%} of its {budget} budget"
            )
        if (
            counted > budget
        ):  # the sizing did not converge: the request would be refused for its length, not for memory
            bad.append(
                f"rung {rung}: sized prompt counts {counted} tokens, over its {budget} budget"
            )
        timeout = (
            float(k["timeout_base_s"]) + float(k["timeout_per_ktok_s"]) * counted / 1000
        )
        body = {
            "messages": w.messages(prompt),
            "max_tokens": decode,
            **w.thinking_off(card),
        }
        before = ml.snapshot(ctx)
        cold = stream(ctx, body, timeout)
        verdict_cold = verdict(cold)
        if verdict_cold != "ok" and verdict_cold != "refusal":
            bad.append(f"rung {rung}: {verdict_cold}")
            evidence["rungs"][rung] = row
            if (
                cold["status"] is None
            ):  # a dead server answers no further rung; a timeout is not a crash, but the ladder stops too
                stop = True
                break
            continue
        if verdict_cold == "refusal":
            row["outcome"] = "refusal"
            evidence["rungs"][rung] = row
            continue
        if cold["cached"] != 0:
            bad.append(
                f"rung {rung}: the cold request reported cached_tokens {cold['cached']} (not cold)"
            )
        want = shelf * 7 + 3
        got = recall_number(cold["text"], want)
        row.update(
            recall_expected=want, recall_got=got, reply=cold["text"][:600]
        )  # the whole reply (up to 600 characters), not a slice of it
        if got != want:
            msg = f"rung {rung}: recall wrong: shelf {shelf} volume {want}, reply {cold['text'][:600]!r}"
            if recall_unjudged(
                cell.params.get("recall_ceiling"),
                (ctx.model or {}).get("id") or ctx.vars["model"],
                rung,
            ):
                row["recall_beyond_ceiling"] = (
                    True  # a model limit measured on stock mlx-vlm: noted, not a defect
                )
                evidence.setdefault("recall_notes", []).append(msg)
            else:
                bad.append(msg)
        warm = stream(ctx, body, timeout)
        verdict_warm = verdict(warm)
        if verdict_warm != "ok":
            shown = json.dumps(warm["err"]) if warm["err"] is not None else warm["text"]
            log_tail, _ = ml.read_log(ctx) if hasattr(ml, "read_log") else ("", 0)
            row["repeat_refusal"] = {
                "error": shown[:600],
                "server_log": [
                    ln[:300]
                    for ln in log_tail.splitlines()
                    if re.search(r"admission|held|holder|refus|memory", ln, re.I)
                ][-30:],
            }
            bad.append(f"rung {rung}: repeat request {verdict_warm}: {shown[:200]}")
            evidence["rungs"][rung] = row
            if warm["status"] is None:
                stop = True
                break
            continue
        if claims and warm["cached"] < 1:
            bad.append(
                f"rung {rung}: the card claims a prefix cache but the repeated prompt reported cached_tokens 0"
            )
        after = ml.snapshot(ctx)
        row.update(
            outcome="ok",
            prompt_tokens=cold["prompt_tokens"],
            ttft_cold_s=_r(cold["ttft"]),
            ttft_warm_s=_r(warm["ttft"]),
            decode_tps_cold=_r(cold["decode_tps"]),
            decode_tps_warm=_r(warm["decode_tps"]),
            decode_noise_pct=noise_pct(cold["decode_tps"], warm["decode_tps"]),
            warm_cached_tokens=warm["cached"],
            warm_same_reply=warm["text"] == cold["text"],
            peak_gib=round(after["peak"] / GIB, 2),
            footprint_gib=round(after["footprint"] / GIB, 2),
            active_before_gib=round(before["active"] / GIB, 2),
        )
        metrics += [
            {
                "name": "ttft_cold_s",
                "value": row["ttft_cold_s"],
                "unit": "s",
                "kind": "speed",
                "ctx": rung,
                "n": 1,
            },
            {
                "name": "ttft_warm_s",
                "value": row["ttft_warm_s"],
                "unit": "s",
                "kind": "speed",
                "ctx": rung,
                "n": 1,
            },
            {
                "name": "decode_tps",
                "value": row["decode_tps_cold"],
                "unit": "tok/s",
                "kind": "speed",
                "ctx": rung,
                "n": 2,
                "noise_pct": row["decode_noise_pct"],
            },
            {
                "name": "mem_peak_gib",
                "value": row["peak_gib"],
                "unit": "GiB",
                "kind": "memory",
                "ctx": rung,
            },
            {
                "name": "mem_footprint_gib",
                "value": row["footprint_gib"],
                "unit": "GiB",
                "kind": "memory",
                "ctx": rung,
            },
        ]
        evidence["rungs"][rung] = row
    if stop:
        evidence["stopped"] = True
    else:
        time.sleep(ml.idle_wait(k))
    idle = ml.snapshot(ctx)
    unowned, top = ml.census_unowned_gib(ctx)
    other_growth = (idle["other"] - base["other"]) / GIB
    # Active memory no owner claims at idle (the ledger's own remainder), not growth over a baseline snapshot: a baseline taken
    # while named owners (the prefix cache) claimed bytes that were not Metal-active yet reads low, and the later move of those
    # same bytes into Metal looked like a 10 GiB leak (229K rung, owners 63.8 GiB at both ends, active 54.05 then 64.67).
    named_idle = sum(v for k, v in idle["owners"].items() if k != "other")
    named_base = sum(v for k, v in base["owners"].items() if k != "other")
    owners_over_active_gib = max(0, named_idle - idle["active"]) / GIB
    base_owners_over_active_gib = max(0, named_base - base["active"]) / GIB
    excess = other_growth  # active bytes no owner claims, grown since the baseline
    cache_growth = (idle["cache"] - base["cache"]) / GIB
    if unowned > float(k["unowned_gib"]):
        bad.append(
            f"census: {unowned:.2f} GiB of arrays held by no Python owner (limit {k['unowned_gib']}); top {top}"
        )
    if other_growth > float(k["unowned_gib"]):
        bad.append(
            f"ledger: unowned ('other') memory grew {other_growth:.2f} GiB after idle (limit {k['unowned_gib']})"
        )
    if excess > float(k["idle_slack_gib"]):
        bad.append(
            f"idle: Metal active is {excess:.2f} GiB above the post-load baseline beyond owned caches (limit {k['idle_slack_gib']})"
        )
    if cache_growth > float(k["cache_slack_gib"]):
        bad.append(
            f"idle: the allocator cache holds {cache_growth:.2f} GiB more than at baseline (limit {k['cache_slack_gib']})"
        )
    follow = verdict(
        stream(
            ctx,
            {
                "messages": w.messages("Reply with one word: ok."),
                "max_tokens": 8,
                **w.thinking_off(card),
            },
            300,
        )
    )
    if follow != "ok":
        bad.append(f"follow-up request after idle: {follow}")
    evidence.update(
        baseline_active_gib=round(base["active"] / GIB, 2),
        idle_excess_gib=round(excess, 2),
        owners_over_active_gib=round(owners_over_active_gib, 2),
        baseline_owners_over_active_gib=round(base_owners_over_active_gib, 2),
        unowned_census_gib=round(unowned, 2),
        unowned_ledger_growth_gib=round(other_growth, 2),
        restart_half="not run: a server restart needs a session of its own (see soak_agent.toml for the idle gap)",
    )
    metrics += [
        {
            "name": "mem_idle_excess_gib",
            "value": round(excess, 3),
            "unit": "GiB",
            "kind": "memory",
        },
        *ml.idle_state_metrics(idle),
        {
            "name": "mem_unowned_gib",
            "value": round(unowned, 3),
            "unit": "GiB",
            "kind": "memory",
        },
    ]
    if bad:  # a FAIL keeps its rungs and idle fields: they are the evidence of why
        return Outcome("FAIL", bad, metrics, evidence)
    return Outcome(metrics=metrics, evidence=evidence)


def _r(v):
    return None if v is None else round(v, 3)


register("long_ladder", run, validate)
