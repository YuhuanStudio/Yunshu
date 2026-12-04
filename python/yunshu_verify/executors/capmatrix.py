"""``capmatrix``: the capability matrix rows of one group against the served model.

The rows are data (``scripts/dev/capmatrix.json``: a request, assertions over the reply, the engines they apply to and the
model features they need) shared with the competitor comparison, so this executor runs them with the matrix's own
``run_row`` instead of copying them: an assertion changed in the matrix changes here. A row is N/A when the matrix says
Yunshu does not expose that API or the model lacks the declared feature (``vision``, ``audio``, ``embeddings`` traits;
``thinking`` from the card's reasoning flag); a transport error is a failed row, never a skipped one. The cell passes when
every applicable row passed and at least one was applicable.

    [cell.capmatrix_core]
    kind = "capmatrix"
    group = "core"
"""

from __future__ import annotations

import importlib.util
from functools import cache

from .. import REPO_ROOT
from ..spec import Cell
from . import Ctx, Fail, Outcome, register
from . import _wire as w

ENGINE = "yunshu"
FEATURE_TRAITS = ("vision", "audio", "embeddings")


@cache
def matrix_module():
    path = REPO_ROOT / "scripts" / "dev" / "capmatrix.py"
    spec = importlib.util.spec_from_file_location("capmatrix_rows", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def groups() -> list[str]:
    return sorted({r["group"] for r in matrix_module().load_matrix()["rows"]})


def validate(cell: Cell) -> None:
    if cell.params.get("group") not in groups():
        raise ValueError(f"group must be one of {groups()}")


UNCLOSED_ROWS = ("reasoning_split", "reasoning_stream")


def unclosed_think(
    stock: dict | None, model: str, row_id: str, detail: str
) -> str | None:
    """The source naming why this row cannot answer for this model: stock mlx-vlm, thinking on, greedy, never closed its
    think block in the row's budget, so the empty answer is the model's (spec ``stock_never_closes``), not the engine's."""
    known = stock or {}
    if row_id in UNCLOSED_ROWS and model in known and "nonempty : got " in detail:
        return str(known[model])
    return None


def model_key(ctx: Ctx) -> str:
    return w.model_key(ctx)


def features(ctx: Ctx) -> set[str]:
    have = {t for t in (ctx.model or {}).get("traits", ()) if t in FEATURE_TRAITS}
    if ((w.card(ctx).get("yunshu") or {}).get("reasoning") or {}).get("supported"):
        have.add("thinking")
    return have


def run(cell: Cell, ctx: Ctx) -> Outcome | None:
    mod = matrix_module()
    rows = [r for r in mod.load_matrix()["rows"] if r["group"] == cell.params["group"]]
    cl = mod.Client(
        str(ctx.client.base_url),
        ctx.vars["model"],
        float(cell.params.get("timeout", 900)),
    )
    have = features(ctx)
    card = w.card(ctx)
    status: dict[str, str] = {}
    bad: list[str] = []
    notes: dict[str, str] = {}
    for row in rows:
        miss = [f for f in row.get("requires", []) if f not in have]
        if ENGINE not in row["applies"] or miss:
            status[row["id"]] = "na"
            continue
        if (
            w.always_thinks(card)
            and "max_tokens" not in row["id"]
            and not any(a.get("value") == "length" for a in row.get("asserts", []))
        ):  # the matrix's budgets assume an answer-first model: leave room after the thinking
            row = (
                {
                    **row,
                    "body": {
                        **row["body"],
                        "max_tokens": w.budget(
                            card, int(row["body"].get("max_tokens", 0))
                        ),
                    },
                }
                if row.get("body", {}).get("max_tokens")
                else row
            )
        if row.get("think") is True and (
            on := w.thinking_on(card)
        ):  # a toggle model that defaults thinking off: ask for it
            row = {**row, "body": {**on, **row.get("body", {})}}
        if row.get("think") is True and (
            hard := (cell.params.get("think_prompt") or {}).get(model_key(ctx))
        ):
            msgs = [
                dict(m) for m in row["body"]["messages"]
            ]  # a model that answers a trivial prompt without opening its thinking block (b46 probe: gemma-4-e4b answered "42" in 3 tokens and thought 568-616 tokens on a hard one)
            msgs[-1]["content"] = hard
            row = {**row, "body": {**row["body"], "messages": msgs}}
        res = mod.run_row(cl, row)
        status[row["id"]] = res["status"]
        note = (
            unclosed_think(
                cell.params.get("stock_never_closes"),
                model_key(ctx),
                row["id"],
                str(res["detail"]),
            )
            if res["status"] != "pass"
            else None
        )
        if note:
            status[row["id"]] = "noted"
            notes[row["id"]] = note
        elif res["status"] != "pass":
            bad.append(f"{row['id']}: {str(res['detail'])[:240]}")
    ran = [i for i, s in status.items() if s != "na"]
    if bad:
        raise Fail(f"{len(bad)} of {len(ran)} rows failed: " + " | ".join(bad))
    if not ran:
        return Outcome(
            "N/A",
            [
                f"every row of group {cell.params['group']} is N/A for this model (features {sorted(have)})"
            ],
        )
    return Outcome(evidence={"rows": status, "stock_never_closes": notes})


register("capmatrix", run, validate)
