"""``agent_eval``: GENERATED multi-turn tool-using tasks against the served model, scored fail closed (F18) and tool-dependency chains (F19).

The teacher-forced agentic corpus (``agentic``) scores gold tokens; this cell lets the model act. A seeded generator makes tasks, an
in-process tool environment answers each call (the same seed gives the same tasks, tool results and expected answers on every run
and model), and the model's own replies are echoed back as a client would.

``mode = "tasks"`` (F18), task kinds rotate: a price lookup, two lookups plus an ``add`` call, and a file read that names a version.
``mode = "chains"`` (F19): a chain of ``lookup`` calls where each call's key comes from the previous result (``next=<key>``), ending
in ``code=<CODE>``; the depth list is ``depths`` and every result carries ``pad_tokens`` of filler, so the answer needs the whole
history rather than a guess. A chain passes only when every link was followed in order (a call with another key is counted and fails the chain).

Per task: every tool call is checked against the declared schema (known name, JSON-object arguments, required keys, string / integer
types, no unknown keys), tool markup in the text is a leak, and the task passes only when the final reply carries the expected value.
A task that raises (HTTP failure, step budget exhausted) is a failed attempt and stays in the denominator. Reported: pass rate, valid
call rate, leaked markup, TTFT (streamed, median / p95), prompt / cached tokens and, with a claimed prefix cache, the cached share of
the previous prompt on turns that follow a prompt of at least one checkpoint grid. KV quantisation is lossy, so a cell that sets
``YUNSHU_KV_PRECISION`` in its ``env`` is a SEPARATE cell: its numbers carry ``kv_quant`` in the evidence and metric names and are
never averaged with the lossless cell's.

    [cell.agent_eval_tasks]
    kind = "agent_eval"
    mode = "tasks"
    tasks = 12
"""

from __future__ import annotations

import json
import random
import statistics
from typing import Any

from ..spec import Cell
from . import Ctx, Fail, Outcome, register
from . import _wire as w
from .agent_session import CACHE_SHARE, GRID, WORDS, system_prompt

KNOBS = {
    "tasks": 12,
    "seed": 18,
    "max_tokens": 256,
    "rules": 150,
    "min_pass": 0.9,
    "min_valid": 0.95,
    "chains_per_depth": 3,
    "pad_tokens": 300,
}
MODES = ("tasks", "chains")
DEFAULT_DEPTHS = (2, 3, 4)
LEAK_MARKERS = (
    "<tool_call>",
    "</tool_call>",
    "<function=",
    "<|tool_call",
    "[TOOL_CALLS]",
)

TOOLS: dict[str, dict] = {
    "lookup": {
        "properties": {"key": "string"},
        "required": ["key"],
        "description": "Look up a record by key; returns its fields.",
    },
    "add": {
        "properties": {"a": "integer", "b": "integer"},
        "required": ["a", "b"],
        "description": "Add two integers.",
    },
    "read_file": {
        "properties": {"path": "string"},
        "required": ["path"],
        "description": "Read a file from the working tree.",
    },
}


def tool_specs() -> list[dict]:
    kinds = {"string": "string", "integer": "integer"}
    return [
        {
            "type": "function",
            "function": {
                "name": n,
                "description": t["description"],
                "parameters": {
                    "type": "object",
                    "properties": {
                        k: {"type": kinds[v]} for k, v in t["properties"].items()
                    },
                    "required": t["required"],
                },
            },
        }
        for n, t in TOOLS.items()
    ]


def call_problems(call: dict) -> list[str]:
    """What is wrong with one tool call against the declared schema (empty: valid)."""
    fn = call.get("function") or {}
    name = fn.get("name")
    if name not in TOOLS:
        return [f"unknown tool {name!r}"]
    try:
        args = json.loads(fn.get("arguments") or "{}")
    except ValueError:
        return [f"{name}: arguments are not JSON"]
    if not isinstance(args, dict):
        return [f"{name}: arguments are not a JSON object"]
    t, bad = TOOLS[name], []
    bad += [f"{name}: missing {k!r}" for k in t["required"] if k not in args]
    bad += [f"{name}: unknown argument {k!r}" for k in args if k not in t["properties"]]
    for k, v in args.items():
        want = t["properties"].get(k)
        if want == "string" and not isinstance(v, str):
            bad.append(f"{name}: {k} must be a string")
        if want == "integer" and (not isinstance(v, int) or isinstance(v, bool)):
            bad.append(f"{name}: {k} must be an integer")
    return bad


# ── generated tasks and their tool environment ──────────────────────────────────────────────────────────────


def _name(rng: random.Random) -> str:
    return f"{rng.choice(WORDS)}-{rng.randrange(100, 999)}"


def _filler(rng: random.Random, tokens: int) -> str:
    return " ".join(
        f"{rng.choice(WORDS)}{rng.randrange(10)}" for _ in range(max(0, tokens // 2))
    )


def make_tasks(seed: int, n: int) -> list[dict]:
    """``n`` tasks of ``{id, kind, prompt, env, expect, steps}``; ``env`` maps a (tool, argument) pair to its result text."""
    out = []
    for i in range(n):
        rng = random.Random(seed * 100003 + i)
        kind = ("price", "sum", "file")[i % 3]
        if kind == "price":
            item, val = _name(rng), rng.randrange(100, 9000)
            env = {("lookup", item): f"item={item} price={val}"}
            task = {
                "prompt": f"What is the price of item {item}? Use the lookup tool and reply with the number only.",
                "expect": [str(val)],
                "steps": 1,
            }
        elif kind == "sum":
            a, b = _name(rng), _name(rng)
            va, vb = rng.randrange(10, 900), rng.randrange(10, 900)
            env = {
                ("lookup", a): f"item={a} stock={va}",
                ("lookup", b): f"item={b} stock={vb}",
            }
            task = {"prompt": f"Look up the stock of {a} and of {b} with the lookup tool, add the two numbers with the add tool and reply with the total only.",
                    "expect": [str(va + vb)], "steps": 3}  # fmt: skip
        else:
            path, ver = (
                f"src/{rng.choice(WORDS)}/{rng.choice(WORDS)}_{rng.randrange(100)}.py",
                f"{rng.randrange(1, 9)}.{rng.randrange(0, 40)}.{rng.randrange(0, 99)}",
            )
            env = {("read_file", path): f'VERSION = "{ver}"\n' + _filler(rng, 200)}
            task = {
                "prompt": f"Read {path} with the read_file tool and reply with the VERSION it declares.",
                "expect": [ver],
                "steps": 1,
            }
        out.append({"id": f"{kind}-{i}", "kind": kind, "env": env, **task})
    return out


def make_chains(seed: int, depths: list[int], per_depth: int, pad: int) -> list[dict]:
    """Dependency chains: lookup(k0) -> ``next=k1`` ... -> ``code=CODE``. ``order`` is the key every call must carry, in order."""
    out = []
    for d in depths:
        for j in range(per_depth):
            rng = random.Random(seed * 7919 + d * 101 + j)
            keys = [_name(rng) for _ in range(d)]
            code = f"{rng.choice(WORDS).upper()}-{rng.randrange(1000, 9999)}"
            env = {}
            for i, k in enumerate(keys):
                tail = f"next={keys[i + 1]}" if i + 1 < d else f"code={code}"
                env[("lookup", k)] = f"record {k}: {tail}\nnotes: {_filler(rng, pad)}"
            out.append({"id": f"chain{d}-{j}", "kind": f"chain{d}", "depth": d, "env": env, "order": keys, "expect": [code], "steps": d,
                        "prompt": f"Start with the key {keys[0]}. Call lookup on it; every result either names the next key (`next=`) to look up or ends in `code=`. "
                                  "Follow the links with lookup until you reach the code, then reply with the code only."})  # fmt: skip
    return out


def tool_result(task: dict, name: str, args: dict) -> str:
    if name == "add":
        return str(args["a"] + args["b"])
    hit = task["env"].get(
        (name, str(args.get("key") if name == "lookup" else args.get("path")))
    )
    return hit if hit is not None else "error: not found"


# ── one task ────────────────────────────────────────────────────────────────────────────────────────────────


def run_task(ctx: Ctx, task: dict, k: dict, system: str, extra: dict) -> dict:
    """Drive one task to its final reply or its step budget; a transport / HTTP failure is recorded as the task's error."""
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": system},
        {"role": "user", "content": task["prompt"]},
    ]
    rec: dict[str, Any] = {
        "id": task["id"],
        "kind": task["kind"],
        "turns": [],
        "calls": 0,
        "invalid": 0,
        "problems": [],
        "leaks": 0,
        "out_of_order": 0,
        "passed": False,
        "error": None,
    }
    budget, seen = int(task["steps"]) + 3, 0
    try:
        for _ in range(budget):
            g = w.chat(
                ctx,
                {
                    "messages": msgs,
                    "max_tokens": int(k["max_tokens"]),
                    "tools": tool_specs(),
                    "tool_choice": "auto",
                    **extra,
                },
                stream=True,
            )
            rec["turns"].append(
                {
                    "prompt": int(g.usage.get("prompt_tokens") or 0),
                    "cached": g.cached,
                    "ttft_s": g.ttft_s,
                    "completion": int(g.usage.get("completion_tokens") or 0),
                }
            )
            if any(m in g.content for m in LEAK_MARKERS):
                rec["leaks"] += 1
            if not g.tool_calls:
                rec["final"] = g.content
                chain_ok = "order" not in task or (
                    seen == len(task["order"]) and rec["out_of_order"] == 0
                )  # every link followed, in order, from the previous result
                rec["passed"] = (
                    all(e in g.content for e in task["expect"])
                    and rec["leaks"] == 0
                    and chain_ok
                )
                return rec
            calls, results = [], []
            for i, c in enumerate(g.tool_calls):
                rec["calls"] += 1
                bad = call_problems(c)
                if bad:
                    rec["invalid"] += 1
                    rec["problems"] += bad
                    args, name = {}, (c.get("function") or {}).get("name") or "unknown"
                    res = "error: invalid call"
                else:
                    name = c["function"]["name"]
                    args = json.loads(c["function"].get("arguments") or "{}")
                    if "order" in task and name == "lookup":
                        if (
                            seen < len(task["order"])
                            and args.get("key") == task["order"][seen]
                        ):
                            seen += 1
                        else:
                            rec["out_of_order"] += 1
                    res = tool_result(task, name, args)
                tid = c.get("id") or f"call_{len(rec['turns'])}_{i}"
                calls.append(
                    {
                        "id": tid,
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(args)},
                    }
                )
                results.append({"role": "tool", "tool_call_id": tid, "content": res})
            msgs = [
                *msgs,
                {
                    "role": "assistant",
                    "content": g.content or None,
                    "tool_calls": calls,
                },
                *results,
            ]
        rec["error"] = f"no final reply within {budget} turns"
    except Fail as e:
        rec["error"] = str(e)[:200]
    return rec


# ── judging ─────────────────────────────────────────────────────────────────────────────────────────────────


def _pct(xs: list[float], q: float) -> float:
    s = sorted(xs)
    return s[min(len(s) - 1, int(q * len(s)))] if s else 0.0


def summarize(recs: list[dict], claims_cache: bool) -> dict:
    """Aggregate numbers of a run; failed attempts count in ``tasks``."""
    n = len(recs)
    calls = sum(r["calls"] for r in recs)
    ttfts = [t["ttft_s"] for r in recs for t in r["turns"] if t["ttft_s"] is not None]
    pairs = [
        (a["prompt"], b["cached"])
        for r in recs
        for a, b in zip(r["turns"], r["turns"][1:], strict=False)
        if a["prompt"] >= GRID
    ]
    by_kind: dict[str, list[int]] = {}
    for r in recs:
        by_kind.setdefault(r["kind"], []).append(int(r["passed"]))
    return {
        "tasks": n,
        "passed": sum(r["passed"] for r in recs),
        "failed_attempts": sum(1 for r in recs if r["error"]),
        "pass_rate": round(sum(r["passed"] for r in recs) / n, 4) if n else 0.0,
        "pass_by_kind": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(by_kind.items())},
        "tool_calls": calls,
        "invalid_calls": sum(r["invalid"] for r in recs),
        "valid_call_rate": round(1 - sum(r["invalid"] for r in recs) / calls, 4)
        if calls
        else 0.0,
        "leaked_markup": sum(r["leaks"] for r in recs),
        "out_of_order_calls": sum(r["out_of_order"] for r in recs),
        "ttft_ms_median": round(1000 * statistics.median(ttfts), 1) if ttfts else None,
        "ttft_ms_p95": round(1000 * _pct(ttfts, 0.95), 1) if ttfts else None,
        "prompt_tokens": sum(t["prompt"] for r in recs for t in r["turns"]),
        "cached_tokens": sum(t["cached"] for r in recs for t in r["turns"]),
        "cache_share": round(sum(c for _, c in pairs) / sum(p for p, _ in pairs), 4)
        if pairs
        else None,
        "cache_judged": bool(claims_cache and pairs),
    }


def judge(s: dict, k: dict) -> list[str]:
    bad = []
    if s["tasks"] == 0:
        return ["no task ran"]
    if s["pass_rate"] < float(k["min_pass"]):
        bad.append(
            f"task pass rate {s['pass_rate']:.2f} ({s['passed']}/{s['tasks']}, {s['failed_attempts']} failed attempts counted) < {k['min_pass']}; by kind {s['pass_by_kind']}"
        )
    if s["valid_call_rate"] < float(k["min_valid"]):
        bad.append(
            f"valid tool-call rate {s['valid_call_rate']:.3f} ({s['invalid_calls']} of {s['tool_calls']} calls) < {k['min_valid']}"
        )
    if s["leaked_markup"]:
        bad.append(f"{s['leaked_markup']} turn(s) leaked tool markup into the text")
    if s["cache_judged"] and s["cache_share"] < CACHE_SHARE:
        bad.append(
            f"cached share {s['cache_share']:.2f} of the previous prompt < {CACHE_SHARE} on turns after a prompt of at least {GRID} tokens"
        )
    return bad


def _depths(cell: Cell) -> list[int]:
    return [int(d) for d in cell.params.get("depths", DEFAULT_DEPTHS)]


def validate(cell: Cell) -> None:
    mode = cell.params.get("mode", "tasks")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    for key in KNOBS:
        if key in cell.params and not isinstance(cell.params[key], (int, float)):
            raise ValueError(f"{key} must be a number")
    if (
        int(cell.params.get("tasks", 12)) < 1
        or int(cell.params.get("chains_per_depth", 3)) < 1
    ):
        raise ValueError("tasks and chains_per_depth must be at least 1")
    if not _depths(cell) or min(_depths(cell)) < 2:
        raise ValueError("depths must list chain depths of at least 2")
    for key in ("min_pass", "min_valid"):
        if not 0 <= float(cell.params.get(key, KNOBS[key])) <= 1:
            raise ValueError(f"{key} is a rate in 0..1")


def run(cell: Cell, ctx: Ctx) -> Outcome | None:
    k = {**KNOBS, **{x: cell.params[x] for x in KNOBS if x in cell.params}}
    mode = cell.params.get("mode", "tasks")
    card = w.card(ctx)
    ys = card.get("yunshu") or {}
    if not (ys.get("tools") or {}).get("supported"):
        return Outcome("N/A", ["card declares no tool support"])
    claims = bool((ys.get("prefix_cache") or {}).get("supported"))
    tasks = (
        make_tasks(int(k["seed"]), int(k["tasks"]))
        if mode == "tasks"
        else make_chains(
            int(k["seed"]),
            _depths(cell),
            int(k["chains_per_depth"]),
            int(k["pad_tokens"]),
        )
    )
    system = system_prompt(int(k["rules"]))
    extra = w.thinking_off(card)
    recs = [run_task(ctx, t, k, system, extra) for t in tasks]
    s = summarize(recs, claims)
    raw_kv = dict(cell.env).get("YUNSHU_KV_PRECISION", "bf16")
    kv = {"bf16": "off", "int8": "8"}.get(
        raw_kv, raw_kv.removeprefix("q")
    )  # the metric names keep the bit width
    s |= {
        "mode": mode,
        "seed": int(k["seed"]),
        "kv_quant": kv,
        "failures": [
            {
                "id": r["id"],
                "error": r["error"],
                "problems": r["problems"][:3],
                "final": (r.get("final") or "")[:80],
            }
            for r in recs
            if not r["passed"]
        ][:8],
    }
    tag = f"{mode}" + ("" if kv == "off" else f"@kv{kv}")
    metrics = [
        {
            "name": f"agent_eval:{tag}:pass_rate",
            "value": s["pass_rate"],
            "unit": "ratio",
        },
        {
            "name": f"agent_eval:{tag}:valid_call_rate",
            "value": s["valid_call_rate"],
            "unit": "ratio",
        },
        {
            "name": f"agent_eval:{tag}:leaked_markup",
            "value": s["leaked_markup"],
            "unit": "count",
        },
    ]
    if s["ttft_ms_median"] is not None:
        metrics += [
            {
                "name": f"agent_eval:{tag}:ttft_median",
                "value": s["ttft_ms_median"],
                "unit": "ms",
            },
            {
                "name": f"agent_eval:{tag}:ttft_p95",
                "value": s["ttft_ms_p95"],
                "unit": "ms",
            },
        ]
    if s["cache_share"] is not None:
        metrics.append(
            {
                "name": f"agent_eval:{tag}:cache_share",
                "value": s["cache_share"],
                "unit": "ratio",
            }
        )
    reasons = judge(s, k)
    if not claims:
        s["cache"] = "not claimed by the card: cached_tokens not judged"
    return Outcome("FAIL" if reasons else "PASS", reasons, metrics=metrics, evidence=s)


register("agent_eval", run, validate)
