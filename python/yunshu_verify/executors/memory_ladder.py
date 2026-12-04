"""``memory_ladder``: peak memory, the engine's admission estimate, idle release and the owner ledger across a context ladder.

One loaded session, no extra load. Requests of growing context (``rungs``, tokens; capped by the model's declared window
read from its config or the catalog's ``max_context``, and by the machine's RAM) each end one of two ways: a reply, or the
engine's own memory refusal (4xx, or a stream error, that names memory). A 5xx, an empty reply, a transport failure or a
dead server FAILS the rung: that is the shape of the 500 an out-of-memory prompt once answered with.

Measured per rung from ``/v1/yunshu/memory`` (Metal active / peak, process footprint) and the server log's
``Memory admission: N-token prompt ... estimated X GiB`` line (logged for prompts of 8192 tokens and up). The estimate is
compared with the measured peak above the active memory before the request; it FAILS when the estimate is short by more than
``margin`` of itself and by more than ``floor_gib`` (the engine's estimate already carries its own safety margin, so a real
under-count is an admission bug; a few hundred MiB at a small rung is not). The Metal peak only ever rises, so a rung that does not raise it proves nothing about its own peak and is not
compared.

After the ladder the engine idles (``idle_s``, longer than the engine's 30 s idle trim, which gives the allocator pool and
replay blocks back), then:

* ``memory-census`` holders with no Python owner may total at most ``unowned_gib``;
* the ledger's ``other`` owner (Metal active minus every named owner) may not have grown by more than ``unowned_gib``;
* Metal active, minus the growth of the reclaimable owners (prefix cache and its buffers), is within ``idle_slack_gib`` of
  the post-load baseline, and the allocator cache within ``cache_slack_gib`` of it;
* a short follow-up request raises the footprint by no more than ``idle_slack_gib`` beyond the allocator pool it leaves (the pool
  is kept on purpose until the next idle trim and is its own ledger owner), and the next trim returns that pool to within
  ``pool_return_gib``.

    [cell.memory_ladder]
    kind = "memory_ladder"
    rungs = [1024, 8192, 32768, 65536]
    margin = 0.05
    floor_gib = 0.5
"""

from __future__ import annotations

import contextlib
import json
import re
import time
from pathlib import Path

import httpx

from ..spec import Cell
from . import Ctx, Fail, Outcome, register
from . import _wire as w
from ._heartbeat import read_log
from ._ladder import model_window
from ._ladder import plan_rungs as _plan_rungs
from .identity import facts
from .memory_trace import Sampler, stage_peaks

GIB = 1 << 30
TOKENS_PER_FACT = 14
OWNED_RETAINED = ("apc_ram", "apc_warm", "apc_draft_window", "apc_restore_buffers")
ADMISSION = re.compile(
    r"Memory admission: (\d+)-token prompt \(\+(\d+) max\) estimated ([0-9.]+) GiB"
)
MEMORY_WORDS = re.compile(r"memory|cannot fit|out of gpu", re.I)
DEFAULT_RUNGS = [1024, 8192, 32768, 65536]
KNOBS = {
    "margin": 0.05,
    "floor_gib": 0.5,
    "unowned_gib": 1.0,
    "idle_slack_gib": 1.5,
    "cache_slack_gib": 4.0,
    "pool_return_gib": 0.25,
    "drain_s": 180.0,  # how long past idle_s the cell waits for the engine's idle trim to have run
    "idle_s": None,  # None: the engine's idle trim (idle_memory.IDLE_TRIM_S) + 5 s, so the cell measures the returned state
    "timeout": 900.0,
    "max_tokens": 32,
    # seconds after a reply before its peak is read: the finished reply's cache is stored into the prefix cache ~0.25 s after the
    # request (DECODE_STORE_IDLE_S), and a store that waits for the SSD writer takes as long as the write (13 s at 230K tokens)
    "handover_s": 0.0,
    "trace_hz": 0.0,  # > 0: sample /v1/yunshu/memory this many times a second through each rung and its handover (evidence)
    # 1: right after the last rung's reply a short request goes out and its latency is recorded next to a
    # same-shaped request on the idle session (evidence only; the engine's write-behind must not stall it)
    "probe_after_last": 0,
}


def validate(cell: Cell) -> None:
    p = cell.params
    r = p.get("rungs", DEFAULT_RUNGS)
    if not (
        isinstance(r, list) and r and all(isinstance(x, int) and x >= 256 for x in r)
    ):
        raise ValueError("rungs must be a non-empty list of token counts >= 256")
    if r != sorted(set(r)):
        raise ValueError("rungs must be ascending and unique")
    for k in KNOBS:
        if k in p and not isinstance(p[k], (int, float)):
            raise ValueError(f"{k} must be a number")


def plan_rungs(
    rungs: list[int], window: int | None, total_gib: float | None, max_tokens: int
):
    """(run, skipped): the reply (``max_tokens``) and a template margin must fit the window too."""
    return _plan_rungs(rungs, window, total_gib, reserve=max_tokens + 64)


def estimate_gib(log: str) -> float | None:
    """The estimate the engine logged for the request just made (the last admission line in its slice of the log), or None."""
    found = ADMISSION.findall(log)
    return float(found[-1][2]) if found else None


def sized_prompt(ctx: Ctx, rung: int) -> str:
    """A prompt of ``rung`` tokens. With the served model's tokenizer.json the fact count is searched until the prompt encodes
    to the rung (a fact's number grows with its index, so tokens per fact are not constant: 21 at 12K, 25 at 230K on the Qwen
    tokenizer, and the old 14 made the 131072 rung a 230297-token prompt); without one it falls back to ``TOKENS_PER_FACT``."""
    head = f"Session {ctx.vars.get('nonce', '')}-{rung}. "
    tail = "\nReply with one word: ok."
    path = Path(str(ctx.vars.get("model_dir") or "")) / "tokenizer.json"
    if path.is_file():
        try:
            from tokenizers import Tokenizer

            tok = Tokenizer.from_file(str(path))

            def size(n: int) -> int:
                return len(tok.encode(head + facts(n) + tail).ids)

            lo, hi = 1, max(2, rung // 8)
            while size(hi) < rung:
                lo, hi = hi, hi * 2
            while lo < hi:
                mid = (lo + hi) // 2
                lo, hi = (mid + 1, hi) if size(mid) < rung else (lo, mid)
            return head + facts(lo) + tail
        except Exception:  # noqa: BLE001 - a missing / unreadable tokenizer keeps the old sizing
            pass
    return head + facts(rung // TOKENS_PER_FACT) + tail


def prompt_tokens(log: str) -> int | None:
    """The real token count of the request just made (the rung is sized by the tokenizer, so this equals the rung plus the chat template)."""
    found = ADMISSION.findall(log)
    return int(found[-1][0]) if found else None


def snapshot(ctx: Ctx) -> dict:
    r = ctx.client.get("/v1/yunshu/memory")
    if r.status_code != 200:
        raise Fail(f"GET /v1/yunshu/memory -> {r.status_code}")
    j = r.json()
    owners = {o["kind"]: (o.get("bytes") or 0) for o in j.get("owners", [])}
    return {
        "active": (j.get("mlx") or {}).get("active_bytes") or 0,
        "peak": (j.get("mlx") or {}).get("peak_bytes") or 0,
        "cache": (j.get("mlx") or {}).get("cache_bytes") or 0,
        "footprint": (j.get("process") or {}).get("footprint_bytes") or 0,
        "other": owners.get("other", 0),
        "retained": sum(owners.get(k, 0) for k in OWNED_RETAINED),
        "owners": owners,
        "total_gib": j.get("total_gb"),
    }


def census_unowned_gib(ctx: Ctx) -> tuple[float, list[str]]:
    r = ctx.client.get("/debug/memory-census", params={"min_mib": 64})
    if r.status_code != 200:
        raise Fail(f"GET /debug/memory-census -> {r.status_code}")
    holders = r.json().get("holders") or []
    unowned = sum(h["mib"] for h in holders if "no python holder" in h["holder"]) / 1024
    top = [f"{h['holder'][:60]} {h['mib']:.0f} MiB" for h in holders[:3]]
    return unowned, top


def classify(status: int | None, text: str, err: dict | None) -> str:
    """'ok', 'refusal' (the engine's memory refusal) or a failure reason."""
    if status is None:
        return "no answer: the server dropped the connection (crash)"
    if err is not None or status >= 400:
        shown = json.dumps(err) if err is not None else text
        if status >= 500:
            return f"HTTP {status} instead of a memory refusal: {shown[:160]}"
        if status == 200 or 400 <= status < 500:
            e = (err or {}).get("error", err or {})
            ext = e.get("yunshu") or {} if isinstance(e, dict) else {}
            if ext.get("reason") == "memory_limit" or MEMORY_WORDS.search(shown):
                return "refusal"
            return f"HTTP {status} that does not name memory: {shown[:160]}"
    return "ok"


def ask(ctx: Ctx, body: dict, stream: bool, timeout: float):
    """(status, reply text, error body); status None when the connection failed."""
    body = {"model": ctx.vars["model"], "temperature": 0, **body}
    try:
        if not stream:
            r = ctx.client.post(w.CHAT, json=body, timeout=timeout)
            if r.status_code != 200:
                try:
                    return r.status_code, r.text, r.json()
                except ValueError:
                    return r.status_code, r.text, None
            m = (r.json().get("choices") or [{}])[0].get("message") or {}
            text = (m.get("content") or "") + (m.get("reasoning_content") or "")
            return 200, text + ("x" if m.get("tool_calls") else ""), None
        text, err = "", None
        with ctx.client.stream(
            "POST", w.CHAT, json={**body, "stream": True}, timeout=timeout
        ) as r:
            if r.status_code != 200:
                raw = r.read().decode("utf-8", "replace")
                try:
                    return r.status_code, raw, json.loads(raw)
                except ValueError:
                    return r.status_code, raw, None
            for line in r.iter_lines():
                if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                    continue
                ev = json.loads(line[5:])
                if "error" in ev:
                    err = ev
                for ch in ev.get("choices") or []:
                    d = ch.get("delta") or {}
                    text += (d.get("content") or "") + (
                        d.get("reasoning_content") or ""
                    )
        return 200, text, err
    except httpx.TransportError:
        return None, "", None


IDLE_STATE_NOTE = (
    "The A/B gate compares the idle end states directly (after the settle): Metal active, unattributed bytes ('other') and each "
    "owner's bytes. mem_idle_excess_gib (relative to the baseline snapshot) stays as evidence only."
)


def idle_state_metrics(idle: dict) -> list[dict]:
    """The idle end state, gated arm against arm: Metal active, the unattributed remainder and every owner with bytes."""
    out = [
        {
            "name": "mem_idle_active_gib",
            "value": round(idle["active"] / GIB, 3),
            "unit": "GiB",
            "kind": "memory",
        },
        {
            "name": "mem_idle_other_gib",
            "value": round(idle["other"] / GIB, 3),
            "unit": "GiB",
            "kind": "memory",
        },
    ]
    out.append(  # the footprint after the idle-release window (the allocator pool is trimmed back): the process-level number that does not carry the request's cache
        {
            "name": "mem_idle_footprint_gib",
            "value": round(idle["footprint"] / GIB, 3),
            "unit": "GiB",
            "kind": "memory",
        }
    )
    for kind, nbytes in sorted(idle["owners"].items()):
        if (
            kind != "other"
        ):  # zeros too: an owner present in one arm only must not read as a missing metric
            out.append(
                {
                    "name": f"mem_idle_owner_gib:{kind}",
                    "value": round(nbytes / GIB, 3),
                    "unit": "GiB",
                    "kind": "memory",
                }
            )
    return out


def idle_wait(k: dict) -> float:
    """Seconds of quiet that settle the engine: the knob, or by default the engine's idle trim plus 5 s (never hard-coded, so a
    change of the trim moves the cells with it)."""
    if k.get("idle_s") is not None:
        return float(k["idle_s"])
    from yunshu_engine.idle_memory import IDLE_TRIM_S

    return IDLE_TRIM_S + 5.0


def idle_trims(ctx: Ctx) -> int:
    """How many idle trims (the allocator-pool release) the engine has run: its engagement counter."""
    r = ctx.client.get("/v1/yunshu/status")
    if r.status_code != 200:
        raise Fail(f"GET /v1/yunshu/status -> {r.status_code}")
    return int(
        ((r.json().get("optimizations") or {}).get("idle_memory_return") or {}).get(
            "count"
        )
        or 0
    )


def wait_for_trim(ctx: Ctx, trims_before: int, idle_s: float, drain_s: float) -> None:
    """Quiet time that settles the engine: ``idle_s`` from the last response, then, if the trim has not run yet, until it
    has (bounded). The engine's idle clock starts when its runner drains, not when the client has the last reply: a 128K
    prefix's write-behind to the SSD tier (13 s on 11-26) keeps the runner busy after the response, so a fixed sleep can end
    before the trim is even due and read the pool the request left (11-26 b61 / b62: 5.9 GiB 'above baseline', returned by the
    trim that was due 6 s after the follow-up arrived). Nothing here waits for a state the engine does not reach: past the
    allowance the snapshot is taken and the cell fails on what it sees."""
    time.sleep(idle_s)
    end = time.monotonic() + drain_s
    while idle_trims(ctx) <= trims_before and time.monotonic() < end:
        time.sleep(1.0)


def settled_snapshot(ctx: Ctx, idle_s: float, warm: dict | None = None) -> dict:
    """A snapshot taken the way the idle one is. ``warm`` (a one-word request body) runs first, so one-time lazy allocations of the
    first request exist at this end as they do at the idle end (11-18 27B: a 0.18 GiB buffer already built in one arm's baseline
    and not in the other's read as +0.27 GiB). Then ``idle_s`` without a request (past the engine's idle trim, which returns the
    allocator pool, drops transient references and lets the prefix cache flush to its steady state): the cells before this one
    on the same server leave different amounts of transient bytes, which measured unsettled read as a change of the idle
    excess (-2.15 vs -0.64 GiB with the same end state)."""
    if warm is not None:
        ask(
            ctx, {**warm, "stream": True}, True, 300.0
        )  # a failure here shows in the ladder's own requests
    time.sleep(idle_s)
    return snapshot(ctx)


def followup_diagnosis(
    ctx: Ctx, k: dict, thinking: dict, idle: dict, follow: dict, grew: bool
) -> dict:
    """Why a short follow-up after idle raised the footprint (evidence only, never gates): what grew (Metal active, the
    allocator pool, each owner, the peak), whether the pool goes back after the next idle trim, and whether a second
    follow-up after that trim grows it again (the per-request pool refill) or not (a one-time cost)."""
    gib = lambda a, b: round((a - b) / GIB, 3)  # noqa: E731
    out: dict = {
        "active_growth_gib": gib(follow["active"], idle["active"]),
        "cache_growth_gib": gib(follow["cache"], idle["cache"]),
        "peak_growth_gib": gib(follow["peak"], idle["peak"]),
        "owner_growth_gib": {
            kind: gib(follow["owners"].get(kind, 0), idle["owners"].get(kind, 0))
            for kind in sorted(set(follow["owners"]) | set(idle["owners"]))
            if follow["owners"].get(kind, 0) != idle["owners"].get(kind, 0)
        },
    }
    if not grew:
        return out
    # Which part of a request refills the pool: each variant runs on its own after a trim, so its growth is its own.
    # max_tokens=1 is prefill and the first sample only; 8 adds decode rounds; the repeat of the 8-token prompt is an
    # exact prefix-cache hit (restore, no prefill). A figure present at 1 token is the request's start, one that appears
    # at 8 is decode, one that vanishes on the repeat is prefill / prefix-cache work (the same pool on every model size
    # is a fixed buffer, one that scales with the weights points at a per-weight copy).
    variants = (
        ("max_tokens_1", "Reply with one word: ok.", 1),
        ("max_tokens_8", "Reply with one word: ok.", 8),
        ("max_tokens_8_repeat", "Reply with one word: ok.", 8),
    )
    out["variants"] = {}
    for name, text, max_tokens in variants:
        time.sleep(idle_wait(k))
        settled = snapshot(ctx)
        if name == "max_tokens_1":
            out["after_trim"] = {
                "cache_gib": round(settled["cache"] / GIB, 3),
                "active_gib": round(settled["active"] / GIB, 3),
                "footprint_gib": round(settled["footprint"] / GIB, 3),
            }
        ask(
            ctx,
            {
                "messages": w.messages(text),
                "max_tokens": max_tokens,
                **thinking,
            },
            False,
            float(k["timeout"]),
        )
        after = snapshot(ctx)
        out["variants"][name] = {
            "footprint_growth_gib": gib(after["footprint"], settled["footprint"]),
            "cache_growth_gib": gib(after["cache"], settled["cache"]),
            "active_growth_gib": gib(after["active"], settled["active"]),
            "peak_growth_gib": gib(after["peak"], settled["peak"]),
            "weights_gib": round(after["owners"].get("weights", 0) / GIB, 3),
        }
    return out


def run(cell: Cell, ctx: Ctx) -> Outcome | None:
    k = {**KNOBS, **{x: cell.params[x] for x in KNOBS if x in cell.params}}
    thinking = w.thinking_off(w.card(ctx))
    base = settled_snapshot(
        ctx,
        idle_wait(k),
        {
            "messages": w.messages("Reply with one word: ok."),
            "max_tokens": 8,
            **thinking,
        },
    )
    rungs, skipped = plan_rungs(
        list(
            cell.params.get(
                "rungs", (ctx.model or {}).get("memory_ladder") or DEFAULT_RUNGS
            )
        ),
        model_window(ctx),
        base["total_gib"],
        int(k["max_tokens"]),
    )
    if not rungs:
        return Outcome(
            "INCONCLUSIVE", [f"no rung fits this model and machine: {skipped}"]
        )
    bad: list[str] = []
    metrics: list[dict] = []
    evidence: dict = {"rungs": {}, "skipped": [f"{r}: {why}" for r, why in skipped]}
    seen_peak, offset = base["peak"], read_log(ctx)[1]
    probe_body = {
        "messages": w.messages("Reply with one word: ready."),
        "max_tokens": 8,
        **thinking,
    }
    probe: dict = {}
    if k["probe_after_last"]:
        t0 = time.perf_counter()
        ask(ctx, probe_body, False, float(k["timeout"]))
        probe["baseline_s"] = round(time.perf_counter() - t0, 3)
    for i, rung in enumerate(rungs):
        prompt = sized_prompt(ctx, rung)
        before = snapshot(ctx)
        body = {
            "messages": w.messages(prompt),
            "max_tokens": int(k["max_tokens"]),
            **thinking,
        }
        tracer = (
            Sampler(ctx.client, 1.0 / float(k["trace_hz"])) if k["trace_hz"] else None
        )
        with tracer or contextlib.nullcontext():
            status, text, err = ask(
                ctx, body, stream=i % 2 == 1, timeout=float(k["timeout"])
            )
            if float(k["handover_s"]) > 0 and status == 200:
                time.sleep(float(k["handover_s"]))
        verdict = classify(status, text, err)
        if verdict == "ok" and not text.strip():
            verdict = "HTTP 200 with an empty reply"
        row: dict = {"outcome": verdict if verdict in ("ok", "refusal") else "FAIL"}
        if verdict not in ("ok", "refusal"):
            bad.append(f"rung {rung}: {verdict}")
            evidence["rungs"][rung] = row
            if status is None:
                break  # a dead server answers no further rung
            continue
        if k["probe_after_last"] and i == len(rungs) - 1 and verdict == "ok":
            t0 = time.perf_counter()
            pstatus, ptext, perr = ask(ctx, probe_body, False, float(k["timeout"]))
            probe["after_reply_s"] = round(time.perf_counter() - t0, 3)
            probe["after_reply_outcome"] = classify(pstatus, ptext, perr)
            evidence["probe_after_last"] = probe
        after = snapshot(ctx)
        log, offset = read_log(ctx, offset)
        if verdict == "ok":
            est = estimate_gib(log)
            row["prompt_tokens"] = prompt_tokens(log)
            peak_gib = after["peak"] / GIB
            if tracer is not None:
                row["trace"] = tracer.rows
                row["stages"] = stage_peaks(tracer.rows, before["active"] / GIB)
            row.update(
                peak_gib=round(peak_gib, 2),
                active_gib=round(after["active"] / GIB, 2),
                footprint_gib=round(after["footprint"] / GIB, 2),
            )
            metrics += [
                {
                    "name": "mem_peak_gib",
                    "value": row["peak_gib"],
                    "unit": "GiB",
                    "kind": "memory",
                    "ctx": rung,
                },
                {  # Metal active bytes after the request: the allocator cache is not in it (gated)
                    "name": "mem_active_gib",
                    "value": row["active_gib"],
                    "unit": "GiB",
                    "kind": "memory",
                    "ctx": rung,
                },
                {  # the process footprint right after a request includes the allocator cache the request left (+0.5 GiB = +0.51 GiB of cache in the 32K owner probe): evidence, never gated
                    "name": "mem_footprint_gib",
                    "value": row["footprint_gib"],
                    "unit": "GiB",
                    "kind": "memory",
                    "ctx": rung,
                },
                {
                    "name": "mem_cache_gib",
                    "value": round(after["cache"] / GIB, 3),
                    "unit": "GiB",
                    "kind": "memory",
                    "ctx": rung,
                },
            ]
            if after["peak"] > seen_peak and est is not None:
                measured = (after["peak"] - before["active"]) / GIB
                row.update(
                    estimate_gib=est,
                    measured_gib=round(measured, 2),
                    error_pct=round(100 * (est - measured) / measured, 1)
                    if measured > 0
                    else None,
                )
                metrics.append(
                    {
                        "name": "mem_estimate_error_pct",
                        "value": row["error_pct"],
                        "unit": "%",
                        "kind": "memory",
                        "ctx": rung,
                    }
                )
                if measured - est > max(
                    est * float(k["margin"]), float(k["floor_gib"])
                ):
                    bad.append(
                        f"rung {rung}: admission estimate {est:.2f} GiB is short of the measured {measured:.2f} GiB by more than {100 * float(k['margin']):.0f}% and {float(k['floor_gib']):.1f} GiB"
                    )
            elif est is not None:
                row["estimate_gib"] = est
            seen_peak = max(seen_peak, after["peak"])
        evidence["rungs"][rung] = row
    trims_before = idle_trims(
        ctx
    )  # read straight after the last reply, before the engine's trim is due
    wait_for_trim(ctx, trims_before, idle_wait(k), float(k["drain_s"]))
    idle = snapshot(ctx)
    unowned, top = census_unowned_gib(ctx)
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
    status, text, err = ask(
        ctx,
        {
            "messages": w.messages("Reply with one word: ok."),
            "max_tokens": 8,
            **thinking,
        },
        False,
        float(k["timeout"]),
    )
    if classify(status, text, err) != "ok" or not text.strip():
        bad.append(f"follow-up request after idle: {classify(status, text, err)}")
    follow = snapshot(ctx)
    follow_growth = (follow["footprint"] - idle["footprint"]) / GIB
    pool_growth = (follow["cache"] - idle["cache"]) / GIB
    diagnosis = followup_diagnosis(ctx, k, thinking, idle, follow, pool_growth > 0.5)
    evidence["followup_diagnosis"] = diagnosis
    # The allocator pool a request leaves is kept on purpose until the idle trim (idle_memory.py) and is its own ledger
    # owner (mlx_cache): it is not a retained footprint as long as it goes back at the next trim. What a follow-up may
    # not do is raise the footprint by anything the pool does not explain, nor leave the pool behind after the trim.
    unexplained = follow_growth - max(pool_growth, 0.0)
    if unexplained > float(k["idle_slack_gib"]):
        bad.append(
            f"follow-up request raised the footprint {unexplained:.2f} GiB beyond the allocator pool ({pool_growth:.2f} GiB; limit {k['idle_slack_gib']})"
        )
    returned = (diagnosis.get("after_trim") or {}).get("cache_gib")
    if returned is not None and returned > float(k["pool_return_gib"]):
        bad.append(
            f"follow-up pool of {pool_growth:.2f} GiB was not returned by the next idle trim ({returned:.2f} GiB left)"
        )
    evidence.update(
        baseline_active_gib=round(base["active"] / GIB, 2),
        idle_active_gib=round(idle["active"] / GIB, 2),
        baseline_owners_gib={k: round(v / GIB, 3) for k, v in base["owners"].items()},
        idle_owners_gib={k: round(v / GIB, 3) for k, v in idle["owners"].items()},
        baseline_cache_gib=round(base["cache"] / GIB, 2),
        idle_cache_gib=round(idle["cache"] / GIB, 2),
        idle_excess_gib=round(excess, 2),
        owners_over_active_gib=round(owners_over_active_gib, 2),
        baseline_owners_over_active_gib=round(base_owners_over_active_gib, 2),
        unowned_census_gib=round(unowned, 2),
        unowned_ledger_growth_gib=round(other_growth, 2),
        followup_footprint_growth_gib=round(follow_growth, 2),
        idle_footprint_gib=round(idle["footprint"] / GIB, 2),
        follow_footprint_gib=round(follow["footprint"] / GIB, 2),
        follow_active_gib=round(follow["active"] / GIB, 2),
        follow_cache_gib=round(follow["cache"] / GIB, 2),
    )
    metrics += [
        {
            "name": "mem_idle_excess_gib",
            "value": round(excess, 3),
            "unit": "GiB",
            "kind": "memory",
        },
        *idle_state_metrics(idle),
        {
            "name": "mem_unowned_gib",
            "value": round(unowned, 3),
            "unit": "GiB",
            "kind": "memory",
        },
    ]
    if bad:  # a FAIL keeps its numbers: the rungs and the idle fields are the evidence of why
        return Outcome("FAIL", bad, metrics, evidence)
    return Outcome(metrics=metrics, evidence=evidence)


register("memory_ladder", run, validate)
