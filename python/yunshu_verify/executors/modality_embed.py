"""``modality`` modes for embeddings, scoring and rerank (see modality.py for the evidence each one takes)."""

from __future__ import annotations

import base64
import math
import struct
from typing import Any, cast

from ..spec import Cell
from . import Ctx, Fail, Outcome
from ._client import post_ok


def _cos(a: list[float], b: list[float]) -> float:
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(x * x for x in b))
    return (
        sum(x * y for x, y in zip(a, b, strict=False)) / (na * nb) if na and nb else 0.0
    )


def _embed(ctx: Ctx, inputs: list[str], **extra) -> list[list[float]]:
    j = post_ok(
        ctx,
        "/v1/embeddings",
        json={"model": ctx.vars["model"], "input": inputs, **extra},
    ).json()
    rows = sorted(j.get("data") or [], key=lambda d: d.get("index", 0))
    if len(rows) != len(inputs):
        raise Fail(f"{len(inputs)} inputs returned {len(rows)} embeddings")
    out = [r.get("embedding") for r in rows]
    if any(not isinstance(v, list) or not v for v in out):
        raise Fail("an embedding is not a non-empty float list")
    if any(not math.isfinite(x) for v in out for x in v):
        raise Fail("an embedding holds NaN or Inf")
    if not (j.get("usage") or {}).get("prompt_tokens"):
        raise Fail(f"usage.prompt_tokens is missing or 0: {j.get('usage')}")
    return out


def _embeddings(cell: Cell, ctx: Ctx) -> Outcome:
    a, b, c = (
        "How do I reset a forgotten password on my account?",
        "I forgot my login password; what steps recover the account?",
        "The harbor lighthouse was painted white in the spring of 1932.",
    )
    va, vb, vc = _embed(ctx, [a, b, c])
    bad: list[str] = []
    if len({len(va), len(vb), len(vc)}) != 1:
        bad.append("embeddings of one batch differ in length")
    if _cos(va, vb) <= _cos(va, vc):
        bad.append(
            f"a paraphrase (cos {_cos(va, vb):.3f}) is not nearer than an unrelated text (cos {_cos(va, vc):.3f})"
        )
    if _cos(va, vb) - _cos(va, vc) < 0.05:
        bad.append(
            f"the paraphrase margin over the unrelated text is {_cos(va, vb) - _cos(va, vc):.3f}, under 0.05"
        )
    if abs(math.sqrt(sum(x * x for x in va)) - 1.0) > 0.02:
        bad.append(
            f"the embedding is not unit length (norm {math.sqrt(sum(x * x for x in va)):.3f})"
        )
    single = _embed(ctx, [a])[0]
    ollama = post_ok(
        ctx, "/api/embed", json={"model": ctx.vars["model"], "input": [a]}
    ).json().get("embeddings") or [[]]
    if len(ollama[0]) != len(single) or _cos(ollama[0], single) < 0.999:
        bad.append("/api/embed differs from /v1/embeddings for the same text")
    drift = 1 - _cos(single, va)
    if drift > 1e-3:
        bad.append(
            f"the embedding of a text differs between a batch and a single request (1 - cos = {drift:.2e})"
        )
    dim = len(va)
    trunc = None
    if dim >= 128:
        r = ctx.client.post(
            "/v1/embeddings",
            json={"model": ctx.vars["model"], "input": [a], "dimensions": 64},
            timeout=600,
        )
        if r.status_code == 200:
            t = r.json()["data"][0]["embedding"]
            trunc = len(t)
            if len(t) != 64:
                bad.append(f"dimensions=64 returned {len(t)} floats")
            elif abs(math.sqrt(sum(x * x for x in t)) - 1.0) > 0.02:
                bad.append(
                    f"the truncated embedding is not L2-normalized (norm {math.sqrt(sum(x * x for x in t)):.3f})"
                )
            elif _cos(t, va[:64]) < 0.99:
                bad.append(
                    f"the truncated embedding is not the prefix of the full one (cos {_cos(t, va[:64]):.3f})"
                )
        elif r.status_code < 400 or r.status_code >= 500:
            bad.append(f"dimensions=64 -> {r.status_code}")
    rb = ctx.client.post(
        "/v1/embeddings",
        json={"model": ctx.vars["model"], "input": a, "encoding_format": "base64"},
        timeout=600,
    )
    if rb.status_code != 200:
        bad.append(f"encoding_format=base64 -> {rb.status_code}")
    else:
        raw = base64.b64decode(rb.json()["data"][0]["embedding"])
        floats = list(struct.unpack(f"<{len(raw) // 4}f", raw))
        if len(floats) != dim or _cos(floats, va) < 0.999:
            bad.append(
                f"the base64 embedding ({len(floats)} floats) is not the float one ({dim})"
            )
    over = ctx.client.post(
        "/v1/embeddings",
        json={"model": ctx.vars["model"], "input": [a], "dimensions": dim * 4 + 7},
        timeout=600,
    )
    if over.status_code >= 500:
        bad.append(
            f"dimensions larger than the model's {dim} -> {over.status_code} (must be a 4xx or clamped)"
        )
    elif over.status_code == 200 and len(over.json()["data"][0]["embedding"]) > dim:
        bad.append(
            "dimensions larger than the model's returned more floats than the model has"
        )
    if bad:
        raise Fail("; ".join(bad))
    return Outcome(
        evidence={
            "dim": dim,
            "truncated_dim": trunc,
            "paraphrase_cos": round(_cos(va, vb), 4),
            "unrelated_cos": round(_cos(va, vc), 4),
        },
        metrics=[
            {
                "name": "batch_vs_single_drift",
                "value": drift,
                "unit": "1-cos",
                "kind": "identity",
            }
        ],
    )


def _scoring(cell: Cell, ctx: Ctx) -> Outcome:
    m = ctx.vars["model"]
    sims = []
    for t2 in ("a feline on a rug", "quarterly tax filing deadlines"):
        j = post_ok(
            ctx,
            "/v1/score",
            json={"model": m, "text_1": "a cat on a mat", "text_2": t2},
        ).json()
        sc = (j.get("data") or [{}])[0].get("score")
        if not isinstance(sc, (int, float)) or not math.isfinite(sc):
            raise Fail(f"/v1/score returned no numeric score: {j}")
        sims.append(sc)
    bad = []
    if sims[0] <= sims[1]:
        bad.append(
            f"the paraphrase scores {sims[0]:.3f}, not above the unrelated text's {sims[1]:.3f}"
        )
    labels = ["positive", "negative"]
    j = post_ok(
        ctx,
        "/v1/classify",
        json={
            "model": m,
            "input": "I loved it, this is wonderful and delightful!",
            "labels": labels,
        },
    ).json()
    rows = j.get("data") or j.get("results") or []
    top = None
    if rows:
        row = rows[0]
        scores = row.get("scores") or row.get("probs") or row.get("probabilities")
        if isinstance(scores, dict):
            top = max(scores, key=cast("Any", scores.get))
        elif isinstance(scores, list) and len(scores) == len(labels):
            top = labels[max(range(len(labels)), key=lambda i: scores[i])]
        else:
            top = row.get("label")
    if top != "positive":
        bad.append(
            f"/v1/classify put {top!r} on top for a clearly positive text: {str(j)[:160]}"
        )
    if bad:
        raise Fail("; ".join(bad))
    return Outcome(
        evidence={
            "paraphrase_score": round(sims[0], 4),
            "unrelated_score": round(sims[1], 4),
        }
    )


def _rerank(cell: Cell, ctx: Ctx) -> Outcome:
    docs = [
        "Bananas are rich in potassium and grow in tropical climates.",
        "To renew a passport, submit the application form and two photographs to the consulate.",
        "The Pacific Ocean is the largest and deepest of Earth's oceans.",
    ]
    j = post_ok(
        ctx,
        "/v1/rerank",
        json={
            "model": ctx.vars["model"],
            "query": "How do I renew my passport?",
            "documents": docs,
        },
    ).json()
    res = j.get("results") or []
    if len(res) != len(docs):
        raise Fail(f"{len(docs)} documents returned {len(res)} results")
    scores = [r.get("relevance_score") for r in res]
    if any(not isinstance(s, (int, float)) or not math.isfinite(s) for s in scores):
        raise Fail(f"relevance scores are not finite numbers: {scores}")
    if scores != sorted(scores, reverse=True):
        raise Fail(f"results are not sorted by relevance: {scores}")
    if res[0].get("index") != 1:
        raise Fail(
            f"the passport document is not first: order {[r.get('index') for r in res]}"
        )
    sc = post_ok(
        ctx,
        "/v1/score",
        json={
            "model": ctx.vars["model"],
            "text_1": "How do I renew my passport?",
            "text_2": docs,
        },
    ).json()
    by_score = [
        r["index"]
        for r in sorted(sc.get("data") or [], key=lambda r: r["score"], reverse=True)
    ]
    if by_score != [r.get("index") for r in res]:
        raise Fail(
            f"/v1/rerank ranks {[r.get('index') for r in res]} but /v1/score orders the same pairs {by_score}"
        )
    return Outcome(
        evidence={"order": [r.get("index") for r in res], "top_score": scores[0]}
    )
