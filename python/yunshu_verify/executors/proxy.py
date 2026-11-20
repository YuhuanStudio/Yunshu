"""``proxy``: deterministic per-change proxies read from one served model (M9 and M10 of the method list).

``needle_depths`` (M9): for each depth a fixed document with the gold needle is scored by ONE teacher-forced prompt-logprobs forward
(``needlelp``): the summed logprob of the gold answer tokens, no generation and no sampling noise. ``spec_prompts`` (M10): greedy decodes
of fixed prompts; the mean accepted length per verify round (``specaccept``, bonus token counted) from each response's ``x_yunshu.speculative``
block, None when the row did not draft. In an A/B arm session the numbers go to the capture sink and ``yunshu-verify ab`` compares the arms
(``compare``); alone the cell only needs every number to exist.

    [cell.ab_proxy]
    kind = "proxy"
    needle_depths = [0.1, 0.5, 0.9]
    needle_facts = 2300
    spec_prompts = [{name = "code", text = "..."}]
"""

from __future__ import annotations

from pathlib import Path

from .. import needlelp, specaccept
from ..spec import Cell
from . import Ctx, Fail, Outcome, register
from . import _wire as w
from .identity import facts

PIN_LINE = "verify: draft depth pinned (CostCurve.observe no-op)"  # printed by target.PIN_DEPTH_CODE when the patch installed
NEEDLE_TOL = 0.05  # nats: the same engine twice gives the same forward; a lossless change moves the summed gold logprob by bf16 noise at most
MAL_TOL = 0.01  # tokens per round, absolute: 27B A/A on pinned arms (and unpinned) gave delta exactly 0 on both prompts


def validate(cell: Cell) -> None:
    p = cell.params
    depths = p.get("needle_depths", [])
    if not (
        isinstance(depths, list)
        and all(isinstance(d, (int, float)) and 0 <= d <= 1 for d in depths)
    ):
        raise ValueError("needle_depths is a list of depths in [0, 1]")
    sp = p.get("spec_prompts", [])
    if not (
        isinstance(sp, list)
        and all(k.get("name") and (("text" in k) != ("facts" in k)) for k in sp)
    ):
        raise ValueError("spec_prompts is a list of {name, text | facts}")
    if not depths and not sp:
        raise ValueError("proxy needs needle_depths and/or spec_prompts")
    if "needle_facts" in p and not (
        isinstance(p["needle_facts"], int) and p["needle_facts"] >= 50
    ):
        raise ValueError("needle_facts is an integer >= 50")


def _gold_ids(ctx: Ctx, gold: str) -> list[int]:
    j = w.post(ctx, "/v1/tokenize", {"prompt": gold, "add_special_tokens": False})
    ids = j.get("tokens")
    if not (isinstance(ids, list) and ids and all(isinstance(i, int) for i in ids)):
        raise Fail(
            f"/v1/tokenize returned no token ids for the gold answer: {str(j)[:160]}"
        )
    return ids


def needle_lp(ctx: Ctx, n_facts: int, depth: float) -> float:
    doc, gold = needlelp.document(n_facts, depth)
    ids = _gold_ids(ctx, gold)
    j = w.post(
        ctx,
        "/v1/completions",
        {
            "model": ctx.vars["model"],
            "prompt": doc + gold,
            "max_tokens": 1,
            "temperature": 0,
            "prompt_logprobs": 0,
        },
    )
    rows = j["choices"][0].get("prompt_logprobs")
    if not rows:
        raise Fail("/v1/completions returned no prompt_logprobs")
    try:
        return needlelp.gold_logprob(rows, ids)
    except ValueError as exc:  # the gold answer tokenizes differently inside the prompt: fail closed, never a made-up number
        raise Fail(f"needle depth {depth}: {exc}") from exc


def spec_mal(ctx: Ctx, body_text: str, max_tokens: int) -> float | None:
    j = w.post(
        ctx,
        w.CHAT,
        {
            "model": ctx.vars["model"],
            "messages": w.messages(body_text),
            "temperature": 0,
            "max_tokens": max_tokens,
            **w.thinking_off(w.card(ctx)),
        },
    )
    return specaccept.mean_accepted_length((j.get("x_yunshu") or {}).get("speculative"))


def run(cell: Cell, ctx: Ctx) -> Outcome | None:
    p = cell.params
    out: dict = {"needle_lp": {}, "mal": {}}
    for d in p.get("needle_depths", []):
        out["needle_lp"][str(d)] = round(
            needle_lp(ctx, int(p.get("needle_facts", 2300)), float(d)), 6
        )
    for k in p.get("spec_prompts", []):
        text = (
            k["text"]
            if "text" in k
            else facts(k["facts"]) + "\nQuestion: which ledger volume is on shelf 12?"
        )
        out["mal"][k["name"]] = spec_mal(ctx, text, int(p.get("max_tokens", 128)))
    log = Path(ctx.vars.get("server_log") or "")
    out["depth_pinned"] = log.is_file() and PIN_LINE in log.read_text(
        errors="replace"
    )  # proof the pin patch ran in this server
    sink = ctx.notes.get("ab_sink")
    if sink:
        sink(cell.id, out)
    return Outcome(evidence=out)


def compare(
    base: dict, cand: dict, needle_tol: float = NEEDLE_TOL, mal_tol: float = MAL_TOL
) -> dict:
    """``{ok, moved, one_sided, na, numbers}``: a needle logprob or a mean accepted length that moved more than its tolerance (``moved``); a
    length one arm has and the other has not (``one_sided``); lengths neither arm has (``na``: no drafter, a reason, not a failure)."""
    moved, one_sided, na = [], [], []
    nums: dict = {"needle_lp": {}, "mal": {}}
    for key, tol in (("needle_lp", needle_tol), ("mal", mal_tol)):
        for n in sorted(set(base.get(key, {})) | set(cand.get(key, {}))):
            b, c = base.get(key, {}).get(n), cand.get(key, {}).get(n)
            nums[key][n] = {
                "base": b,
                "cand": c,
                "delta": None if b is None or c is None else round(c - b, 6),
            }
            if b is None and c is None:
                na.append(
                    f"{key} {n}: neither arm drafted (no drafter on this checkpoint)"
                )
            elif b is None or c is None:
                one_sided.append(
                    f"{key} {n}: base {b} cand {c}: the drafter engaged on one arm only"
                )
            elif abs(c - b) > tol:
                moved.append(
                    f"{key} {n}: {b:.4f} -> {c:.4f} (|delta| {abs(c - b):.4f} > {tol})"
                )
    return {
        "ok": not moved and not one_sided,
        "moved": moved,
        "one_sided": one_sided,
        "na": na,
        "numbers": nums,
    }


register("proxy", run, validate)
