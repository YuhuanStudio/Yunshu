"""``golden``: the served model's greedy output and teacher-forced scores against a recorded golden of the same checkpoint.

The within-version identity gate (same build, same tokens) and the cross-version accuracy gate (a change may move scores
by a little, never systematically) both compare a run with an earlier run of the same model. The earlier run is a golden
file, recorded once on an accepted build; a cell with no golden is INCONCLUSIVE (it proved nothing), never PASS.

``mode = "digest"``: each prompt is generated greedily and its token digest must equal the golden's. A mismatch names the
first differing token.

``mode = "logprobs"``: each window is scored with ``prompt_logprobs = k`` (one forward pass, ``max_tokens = 1``); against the
golden the cell computes, per position, KL(golden || now) over the golden's top-k tokens plus one bucket for the rest,
the top-1 agreement and the realized-token logprob difference. ``max_kld`` / ``min_top1`` (a mean KL and an agreement
rate) bound them; a build that is bit-identical scores exactly 0 and 1.

The golden lives in ``$YUNSHU_VERIFY_GOLDEN`` (default ``<result store>/golden``) as ``<model id>/<cell id>.json`` with the
hash of the prompt set it was recorded for. ``--record-golden`` records one where none exists (an existing
golden is never overwritten; delete it to re-record), and the recording run is INCONCLUSIVE. In an A/B arm session
(``ctx.notes["ab_sink"]``) the capture goes to the sink instead and the arms are compared by ``yunshu-verify ab``,
with this module's ``_compare_*`` functions.

    [cell.identity_digest]
    kind = "golden"
    mode = "digest"
    max_tokens = 48
    prompt = [{name = "short", text = "..."}, {name = "facts", facts = 120, followup = "Now ask me one more question."}]

    [cell.logprob_drift]
    kind = "golden"
    mode = "logprobs"
    k = 20
    max_kld = 0.002
    min_top1 = 0.99
    window = [{name = "facts", facts = 200}]
"""

from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import math
import os
from pathlib import Path

from ..spec import Cell
from . import Ctx, Fail, Outcome, register
from . import _wire as w
from .identity import facts

MODES = ("digest", "logprobs")


def validate(cell: Cell) -> None:
    p = cell.params
    if p.get("mode") not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    key = "prompt" if p["mode"] == "digest" else "window"
    items = p.get(key)
    if not items or not isinstance(items, list):
        raise ValueError(f"{p['mode']} needs a non-empty `{key}` list")
    names = set()
    for it in items:
        if not it.get("name") or it["name"] in names:
            raise ValueError(f"{key}: every item needs a unique name")
        names.add(it["name"])
        if ("text" in it) == ("facts" in it):
            raise ValueError(f"{key} {it['name']}: exactly one of text and facts")
    if p.get("concurrent") and (p["mode"] != "digest" or len(items) < 2):
        raise ValueError("concurrent needs mode digest and at least two prompts")
    if p["mode"] == "logprobs":
        if not (isinstance(p.get("k"), int) and 1 <= p["k"] <= 20):
            raise ValueError("logprobs needs k between 1 and 20")
        for key in ("max_kld", "min_top1"):
            if not isinstance(p.get(key), (int, float)):
                raise ValueError(f"logprobs needs a number {key}")


RECORD = False  # set by the session command (--record-golden): record the golden where none exists


def golden_dir() -> Path:
    from yunshu_engine import settings

    if settings.get("YUNSHU_VERIFY_GOLDEN"):
        return Path(str(settings.get("YUNSHU_VERIFY_GOLDEN")))
    from ..store import default_root

    return default_root() / "golden"


def text_of(item: dict) -> str:
    return (
        item["text"]
        if "text" in item
        else facts(item["facts"]) + "\nQuestion: which ledger volume is on shelf 12?"
    )


def spec_hash(cell: Cell) -> str:
    key = "prompt" if cell.params["mode"] == "digest" else "window"
    blob = json.dumps(
        [
            cell.params["mode"],
            cell.params.get("k"),
            cell.params.get("max_tokens"),
            [
                (i["name"], text_of(i), *([i["followup"]] if i.get("followup") else []))
                for i in cell.params[key]
            ],
        ]
    )
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def digest(tokens: list[str]) -> str:
    return hashlib.sha256("\x1f".join(tokens).encode()).hexdigest()[:16]


def kl_row(gold: list[dict], now: list[dict]) -> tuple[float, bool]:
    """(KL(gold || now) over gold's tokens plus a rest bucket, whether both rank the same token first)."""
    g = {e["token_id"]: math.exp(e["logprob"]) for e in gold}
    n = {e["token_id"]: math.exp(e["logprob"]) for e in now}
    floor = (
        min(n.values(), default=1e-9) * 0.5
    )  # a golden token the current top-k does not hold is at most the k-th probability
    kl = 0.0
    for t, pg in g.items():
        pn = n.get(t, floor)
        kl += pg * math.log(pg / pn)
    rest_g, rest_n = (
        max(1e-12, 1 - sum(g.values())),
        max(1e-12, 1 - sum(n.get(t, floor) for t in g)),
    )
    kl += rest_g * math.log(rest_g / rest_n)
    top = lambda e: max(e, key=lambda x: x["logprob"])["token_id"]  # noqa: E731
    return max(kl, 0.0), top(gold) == top(now)


def _score(ctx: Ctx, text: str, k: int) -> list[dict]:
    j = w.post(
        ctx,
        w.CHAT,
        {
            "model": ctx.vars["model"],
            "messages": w.messages(text),
            "max_tokens": 1,
            "temperature": 0,
            "prompt_logprobs": k,
            **w.thinking_off(w.card(ctx)),
        },
    )
    rows = (j["choices"][0].get("prompt_logprobs") or [])[1:]
    if not rows or any("top_logprobs" not in r for r in rows):
        raise Fail("the server returned no prompt_logprobs with top_logprobs")
    return [
        {
            "token_id": r["token_id"],
            "logprob": r["logprob"],
            "top_logprobs": r["top_logprobs"],
        }
        for r in rows
    ]


def _record(g) -> dict:
    return {
        "digest": digest(g.tokens),
        "n": len(g.tokens),
        "prompt_tokens": int(g.usage.get("prompt_tokens") or 0),
        "tokens": g.tokens,
        "logprobs": g.logprobs,
        "spec": g.spec,
    }  # spec: x_yunshu speculation counters (ab gspec stages)


def _digest_one(ctx: Ctx, it: dict, p: dict, extra: dict) -> dict:
    g = w.chat(
        ctx,
        {
            "messages": w.messages(text_of(it)),
            "max_tokens": int(p.get("max_tokens", 48)),
            "logprobs": True,
            "top_logprobs": 0,
            **extra,
        },
    )
    return {**_record(g), "_reply": g.content}


def _digest_prompt(ctx: Ctx, it: dict, p: dict, extra: dict) -> dict:
    """The record of one prompt, plus its ``@turn2`` record when the item has a followup."""
    first = _digest_one(ctx, it, p, extra)
    reply = first.pop("_reply", "")
    out = {it["name"]: first}
    if it.get(
        "followup"
    ):  # the next turn: the reply and a new question (it resumes the cache the reply left)
        msgs = [
            *w.messages(text_of(it)),
            {"role": "assistant", "content": reply},
            {"role": "user", "content": it["followup"]},
        ]
        g2 = w.chat(
            ctx,
            {
                "messages": msgs,
                "max_tokens": int(p.get("max_tokens", 48)),
                "logprobs": True,
                "top_logprobs": 0,
                **extra,
            },
        )
        out[it["name"] + "@turn2"] = _record(g2)
    return out


def _capture(cell: Cell, ctx: Ctx) -> dict:
    p = cell.params
    extra = w.thinking_off(w.card(ctx))
    if p["mode"] == "digest":
        out: dict = {}
        for it in p["prompt"]:
            out.update(_digest_prompt(ctx, it, p, extra))
        if p.get(
            "concurrent"
        ):  # every prompt at once: each answer must equal its solo answer above
            with cf.ThreadPoolExecutor(max_workers=len(p["prompt"])) as pool:
                both = list(
                    pool.map(lambda it: _digest_one(ctx, it, p, extra), p["prompt"])
                )
            for it, g in zip(p["prompt"], both, strict=True):
                out[it["name"]]["spec"] = w.spec_sum(out[it["name"]]["spec"], g["spec"])
            bad = [
                f"{it['name']}: concurrent answer differs from its solo answer"
                for it, g in zip(p["prompt"], both, strict=True)
                if g["digest"] != out[it["name"]]["digest"]
            ]
            if bad:
                raise Fail("; ".join(bad))
        return out
    return {it["name"]: _score(ctx, text_of(it), int(p["k"])) for it in p["window"]}


def _compare_digest(now: dict, gold: dict) -> tuple[list[str], float]:
    bad, delta = [], 0.0
    for name, g in gold.items():
        if name not in now:
            bad.append(f"{name}: not in this run")
            continue
        if now[name]["digest"] != g["digest"]:
            a, b = g["tokens"], now[name]["tokens"]
            i = next(
                (i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y),
                min(len(a), len(b)),
            )
            bad.append(
                f"{name}: tokens differ from the golden at position {i} ({len(a)} vs {len(b)} tokens)"
            )
        delta = max(
            [
                delta,
                *(
                    abs(x - y)
                    for x, y in zip(g["logprobs"], now[name]["logprobs"], strict=False)
                ),
            ]
        )
    return bad, delta


def _compare_logprobs(now: dict, gold: dict, p: dict) -> tuple[list[str], list[dict]]:
    bad, metrics = [], []
    for name, g in gold.items():
        n = now.get(name)
        if n is None or len(n) != len(g):
            bad.append(
                f"{name}: {len(n) if n else 0} scored positions, the golden has {len(g)} (the prompt tokenizes differently)"
            )
            continue
        rows = [
            kl_row(a["top_logprobs"], b["top_logprobs"])
            for a, b in zip(g, n, strict=True)
        ]
        kld = sum(r[0] for r in rows) / len(rows)
        top1 = sum(r[1] for r in rows) / len(rows)
        dlp = sum(
            abs(a["logprob"] - b["logprob"]) for a, b in zip(g, n, strict=True)
        ) / len(g)
        metrics += [{"name": f"{name}_mean_kld", "value": kld, "unit": "nat", "kind": "quality", "ctx": len(g)},
                    {"name": f"{name}_top1_agreement", "value": top1, "unit": "ratio", "kind": "quality", "ctx": len(g)},
                    {"name": f"{name}_mean_abs_dlogprob", "value": dlp, "unit": "nat", "kind": "quality", "ctx": len(g)}]  # fmt: skip
        if kld > p["max_kld"]:
            bad.append(f"{name}: mean KLD {kld:.5f} > {p['max_kld']}")
        if top1 < p["min_top1"]:
            bad.append(f"{name}: top-1 agreement {top1:.4f} < {p['min_top1']}")
    return bad, metrics


def run(cell: Cell, ctx: Ctx) -> Outcome | None:
    model = (ctx.model or {}).get("id", ctx.vars["model"])
    path = golden_dir() / model / f"{cell.id}.json"
    now = _capture(cell, ctx)
    sink = ctx.notes.get("ab_sink")
    if sink:  # an A/B arm session: the capture is the arm's evidence, `yunshu-verify ab` compares the arms
        sink(cell.id, now)
        return Outcome(evidence={"captured": len(now), "spec_hash": spec_hash(cell)})
    h = spec_hash(cell)
    if not path.exists():
        if RECORD:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"spec_hash": h, "data": now}), encoding="utf-8")
            return Outcome(
                "INCONCLUSIVE",
                [
                    f"golden recorded at {path}; this run verified nothing, run again to compare"
                ],
            )
        return Outcome(
            "INCONCLUSIVE",
            [
                f"no golden for {model}/{cell.id} (record one on an accepted build with --record-golden)"
            ],
        )
    stored = json.loads(path.read_text(encoding="utf-8"))
    if stored["spec_hash"] != h:
        return Outcome(
            "INCONCLUSIVE",
            [
                f"the golden at {path} was recorded for another prompt set; delete it to re-record"
            ],
        )
    if cell.params["mode"] == "digest":
        bad, delta = _compare_digest(now, stored["data"])
        metrics = [
            {
                "name": "max_logprob_delta",
                "value": delta,
                "unit": "nat",
                "kind": "identity",
            }
        ]
    else:
        bad, metrics = _compare_logprobs(now, stored["data"], cell.params)
    if bad:
        raise Fail("; ".join(bad))
    return Outcome(
        metrics=metrics, evidence={"golden": str(path), "items": len(stored["data"])}
    )


register("golden", run, validate)
