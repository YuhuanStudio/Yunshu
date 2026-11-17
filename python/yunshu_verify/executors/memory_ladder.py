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
* a short follow-up request leaves the footprint within ``idle_slack_gib`` of the idle level.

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
import threading
import time
from pathlib import Path

import httpx

from ..spec import Cell
from . import Ctx, Fail, Outcome, register
from . import _wire as w
from .identity import facts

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
    "idle_s": 40.0,  # past the engine's 30 s idle trim (idle_memory.IDLE_TRIM_S): the cell measures the returned state
    "timeout": 900.0,
    "max_tokens": 32,
}


def validate(cell: Cell) -> None:
    p = cell.params
    r = p.get("rungs", DEFAULT_RUNGS)
    if not (isinstance(r, list) and r and all(isinstance(x, int) and x >= 256 for x in r)):
        raise ValueError("rungs must be a non-empty list of token counts >= 256")
    if r != sorted(set(r)):
        raise ValueError("rungs must be ascending and unique")
    for k in KNOBS:
        if k in p and not isinstance(p[k], (int, float)):
            raise ValueError(f"{k} must be a number")


def model_window(ctx: Ctx) -> int | None:
    """The declared context window: the catalog's ``max_context``, else the checkpoint's config."""
    entry = ctx.model or {}
    if entry.get("max_context"):
        return int(entry["max_context"])
    d = ctx.vars.get("model_dir")
    if not d:
        return None
    try:
        cfg = json.loads((Path(d) / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    for c in (cfg, cfg.get("text_config") or {}):
        if c.get("max_position_embeddings"):
            return int(c["max_position_embeddings"])
    return None


def plan_rungs(rungs: list[int], window: int | None, total_gib: float | None, max_tokens: int):
    """(run, skipped): a rung must fit the declared window, and a small machine stops at 32K."""
    run, skipped = [], []
    for r in rungs:
        if window is not None and r + max_tokens + 64 > window:
            skipped.append((r, f"above the declared window of {window} tokens"))
        elif total_gib is not None and total_gib < 48 and r > 32768:
            skipped.append((r, f"above 32K on a {total_gib:.0f} GiB machine"))
        else:
            run.append(r)
    return run, skipped


def read_log(ctx: Ctx, offset: int = 0) -> tuple[str, int]:
    path = ctx.vars.get("server_log")
    if not path:
        return "", 0
    try:
        with open(path, "rb") as f:
            f.seek(offset)
            data = f.read()
    except OSError:
        return "", offset
    return data.decode("utf-8", "replace"), offset + len(data)


def estimate_gib(log: str) -> float | None:
    """The estimate the engine logged for the request just made (the last admission line in its slice of the log), or None."""
    found = ADMISSION.findall(log)
    return float(found[-1][2]) if found else None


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


HEARTBEAT_S = 60.0  # a long prefill (a streamed 128K prompt takes ~18 min) must not look like a hang to the queue


@contextlib.contextmanager
def heartbeat(ctx: Ctx, label: str, every_s: float = HEARTBEAT_S, out=None):
    """Print a progress line every ``every_s`` seconds while a request is in flight: elapsed time, how far the server's
    log grew since the request started and how many prefill steps it logged. gpuq stops a job whose log is silent
    for STALL_MIN minutes; the server answers nothing until its prefill is done, so the waiting side speaks."""
    out = out or (lambda line: print(line, flush=True))
    done = threading.Event()
    start = time.monotonic()
    _, offset0 = read_log(ctx)

    def beat() -> None:
        while not done.wait(every_s):
            log, _ = read_log(ctx, offset0)
            steps = len(re.findall(r"prefill step|layer-major prefill|prefill: ", log))
            out(f"[memory_ladder] {label}: waiting {time.monotonic() - start:.0f} s, server log +{len(log)} bytes, {steps} prefill lines")

    t = threading.Thread(target=beat, daemon=True, name="memory-ladder-heartbeat")
    t.start()
    try:
        yield
    finally:
        done.set()
        t.join(timeout=2)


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
        with ctx.client.stream("POST", w.CHAT, json={**body, "stream": True}, timeout=timeout) as r:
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
                    text += (d.get("content") or "") + (d.get("reasoning_content") or "")
        return 200, text, err
    except httpx.TransportError:
        return None, "", None


def run(cell: Cell, ctx: Ctx) -> Outcome | None:
    k = {**KNOBS, **{x: cell.params[x] for x in KNOBS if x in cell.params}}
    thinking = w.thinking_off(w.card(ctx))
    base = snapshot(ctx)
    rungs, skipped = plan_rungs(
        list(cell.params.get("rungs", (ctx.model or {}).get("memory_ladder") or DEFAULT_RUNGS)),
        model_window(ctx),
        base["total_gib"],
        int(k["max_tokens"]),
    )
    if not rungs:
        return Outcome("INCONCLUSIVE", [f"no rung fits this model and machine: {skipped}"])
    bad: list[str] = []
    metrics: list[dict] = []
    evidence: dict = {"rungs": {}, "skipped": [f"{r}: {why}" for r, why in skipped]}
    seen_peak, offset = base["peak"], read_log(ctx)[1]
    for i, rung in enumerate(rungs):
        prompt = f"Session {ctx.vars.get('nonce', '')}-{rung}. " + facts(rung // TOKENS_PER_FACT) + "\nReply with one word: ok."
        before = snapshot(ctx)
        body = {"messages": w.messages(prompt), "max_tokens": int(k["max_tokens"]), **thinking}
        with heartbeat(ctx, f"rung {rung}"):
            status, text, err = ask(ctx, body, stream=i % 2 == 1, timeout=float(k["timeout"]))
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
        after = snapshot(ctx)
        log, offset = read_log(ctx, offset)
        if verdict == "ok":
            est = estimate_gib(log)
            peak_gib = after["peak"] / GIB
            row.update(peak_gib=round(peak_gib, 2), active_gib=round(after["active"] / GIB, 2), footprint_gib=round(after["footprint"] / GIB, 2))
            metrics += [
                {"name": "mem_peak_gib", "value": row["peak_gib"], "unit": "GiB", "kind": "memory", "ctx": rung},
                {"name": "mem_footprint_gib", "value": row["footprint_gib"], "unit": "GiB", "kind": "memory", "ctx": rung},
            ]
            if after["peak"] > seen_peak and est is not None:
                measured = (after["peak"] - before["active"]) / GIB
                row.update(estimate_gib=est, measured_gib=round(measured, 2), error_pct=round(100 * (est - measured) / measured, 1) if measured > 0 else None)
                metrics.append({"name": "mem_estimate_error_pct", "value": row["error_pct"], "unit": "%", "kind": "memory", "ctx": rung})
                if measured - est > max(est * float(k["margin"]), float(k["floor_gib"])):
                    bad.append(f"rung {rung}: admission estimate {est:.2f} GiB is short of the measured {measured:.2f} GiB by more than {100 * float(k['margin']):.0f}% and {float(k['floor_gib']):.1f} GiB")
            elif est is not None:
                row["estimate_gib"] = est
            seen_peak = max(seen_peak, after["peak"])
        evidence["rungs"][rung] = row
    time.sleep(float(k["idle_s"]))
    idle = snapshot(ctx)
    unowned, top = census_unowned_gib(ctx)
    other_growth = (idle["other"] - base["other"]) / GIB
    owned_growth = max(0, idle["retained"] - base["retained"])
    excess = (idle["active"] - base["active"] - owned_growth) / GIB
    cache_growth = (idle["cache"] - base["cache"]) / GIB
    if unowned > float(k["unowned_gib"]):
        bad.append(f"census: {unowned:.2f} GiB of arrays held by no Python owner (limit {k['unowned_gib']}); top {top}")
    if other_growth > float(k["unowned_gib"]):
        bad.append(f"ledger: unowned ('other') memory grew {other_growth:.2f} GiB after idle (limit {k['unowned_gib']})")
    if excess > float(k["idle_slack_gib"]):
        bad.append(f"idle: Metal active is {excess:.2f} GiB above the post-load baseline beyond owned caches (limit {k['idle_slack_gib']})")
    if cache_growth > float(k["cache_slack_gib"]):
        bad.append(f"idle: the allocator cache holds {cache_growth:.2f} GiB more than at baseline (limit {k['cache_slack_gib']})")
    status, text, err = ask(
        ctx, {"messages": w.messages("Reply with one word: ok."), "max_tokens": 8, **thinking}, False, float(k["timeout"])
    )
    if classify(status, text, err) != "ok" or not text.strip():
        bad.append(f"follow-up request after idle: {classify(status, text, err)}")
    follow = snapshot(ctx)
    follow_growth = (follow["footprint"] - idle["footprint"]) / GIB
    if follow_growth > float(k["idle_slack_gib"]):
        bad.append(f"follow-up request raised the footprint {follow_growth:.2f} GiB over the idle level (limit {k['idle_slack_gib']})")
    evidence.update(
        baseline_active_gib=round(base["active"] / GIB, 2),
        idle_active_gib=round(idle["active"] / GIB, 2),
        idle_excess_gib=round(excess, 2),
        unowned_census_gib=round(unowned, 2),
        unowned_ledger_growth_gib=round(other_growth, 2),
        followup_footprint_growth_gib=round(follow_growth, 2),
    )
    metrics += [
        {"name": "mem_idle_excess_gib", "value": round(excess, 3), "unit": "GiB", "kind": "memory"},
        {"name": "mem_unowned_gib", "value": round(unowned, 3), "unit": "GiB", "kind": "memory"},
    ]
    if bad:  # a FAIL keeps its numbers: the rungs and the idle fields are the evidence of why
        return Outcome("FAIL", bad, metrics, evidence)
    return Outcome(metrics=metrics, evidence=evidence)


register("memory_ladder", run, validate)
