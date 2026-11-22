"""``modal_embed``: the fixed text corpus of ``modal.CORPUS`` embedded in one batch (M13 of the method list).

In an A/B arm session the vectors go to the capture sink and ``yunshu-verify ab --suite modal`` compares the arms by cosine; alone the cell
needs finite, same-length, non-zero vectors.

    [cell.ab_embed]
    kind = "modal_embed"
"""

from __future__ import annotations

import math

from .. import modal
from ..spec import Cell
from . import Ctx, Fail, Outcome, register


def validate(cell: Cell) -> None:
    return None


def run(cell: Cell, ctx: Ctx) -> Outcome | None:
    r = ctx.client.post(
        "/v1/embeddings",
        json={"model": ctx.vars["model"], "input": modal.CORPUS},
        timeout=600,
    )
    if r.status_code != 200:
        raise Fail(f"POST /v1/embeddings -> {r.status_code}: {r.text[:200]}")
    j = r.json()
    rows = sorted(j.get("data") or [], key=lambda d: d.get("index", 0))
    if len(rows) != len(modal.CORPUS):
        raise Fail(f"{len(modal.CORPUS)} texts returned {len(rows)} embeddings")
    vecs = [r.get("embedding") for r in rows]
    if any(not isinstance(v, list) or not v for v in vecs):
        raise Fail("an embedding is not a non-empty float list")
    if len({len(v) for v in vecs}) != 1:
        raise Fail("embeddings of one batch differ in length")
    if any(not math.isfinite(x) for v in vecs for x in v):
        raise Fail("an embedding holds NaN or Inf")
    if any(not any(v) for v in vecs):
        raise Fail("an embedding is the zero vector")
    sink = ctx.notes.get("ab_sink")
    if sink:
        sink(cell.id, {"vectors": vecs})
    return Outcome(evidence={"texts": len(vecs), "dim": len(vecs[0])})


register("modal_embed", run, validate)
