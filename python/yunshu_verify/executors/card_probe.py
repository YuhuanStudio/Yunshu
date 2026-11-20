"""``card_probe``: what the model card claims against what the server does, in both directions.

Each probe names a card flag (a dotted path into ``/v1/models/{id}``), the requests that exercise the capability and
the expectations that mean "it worked". The claim and the measurement are compared: a claimed capability that does not
work is a FAIL, and so is a working capability the card does not claim (the card would be understating the model).
Every result is kept as a ``claimed x measured`` row in the cell's evidence, which is the receipt matrix of the model.

    [[cell.card_vs_measured.probe]]
    name = "logprobs"
    flag = "yunshu.logprobs.supported"       # claimed = the value is truthy (or contains `contains`, for a list)
    step = [{method = "POST", path = "/v1/chat/completions", json = {...}}]   # http_case steps; `${nonce}` is unique per session
    success = [{status = 200}, {json = "choices.0.logprobs.content", nonempty = true}]   # on the last step's answer
    trait = "parallel_tools"   # optional: only models whose catalog entry declares the trait are probed
A non-final step may carry ``require = [expectations]``: a precondition of the capability that, when it does not hold,
makes the measurement "does not work" (a toggle only exists if the model thinks when it is on).
"""

from __future__ import annotations

from typing import Any

from .. import expect as ex
from ..spec import Cell
from . import Ctx, Fail, Outcome, register
from . import _wire as w
from . import http_case as hc


def validate(cell: Cell) -> None:
    probes = cell.params.get("probe")
    if not probes or not isinstance(probes, list):
        raise ValueError("card_probe needs a non-empty `probe` list")
    seen = set()
    for n, pr in enumerate(probes):
        where = f"probe {n}"
        extra = set(pr) - {"name", "flag", "contains", "step", "success", "trait"}
        if extra:
            raise ValueError(f"{where}: unknown keys {sorted(extra)}")
        if not pr.get("name") or pr["name"] in seen:
            raise ValueError(f"{where}: a unique name is required")
        seen.add(pr["name"])
        if not pr.get("flag"):
            raise ValueError(f"{where}: flag (a path into the model card) is required")
        steps = pr.get("step")
        if not steps or not isinstance(steps, list):
            raise ValueError(f"{where}: a non-empty step list is required")
        for st in steps:
            if st.get("method") not in hc.METHODS or not str(
                st.get("path", "")
            ).startswith("/"):
                raise ValueError(f"{where}: method and path of every step are required")
            for e in st.get("require", []):
                ex.validate(e, where)
        if not pr.get("success"):
            raise ValueError(f"{where}: success expectations are required")
        for e in pr["success"]:
            ex.validate(e, where)


def claimed(card: dict, probe: dict) -> bool:
    v = ex.lookup(card, probe["flag"])
    if v is ex.MISSING or v is None:
        return False
    if "contains" in probe:
        return (
            probe["contains"] in v if isinstance(v, (list, tuple, dict, str)) else False
        )
    return bool(v)


def measured(ctx: Ctx, probe: dict) -> tuple[bool, str]:
    """Run the probe's requests; (worked, why not). A server error is never read as "not supported"."""
    saved: dict = dict(ctx.vars)
    last: tuple[Any, ...] = (0, {}, ex.MISSING, "")
    for st in probe["step"]:
        last = hc._send(ctx.client, st, saved)
        if last[0] >= 500:
            raise Fail(
                f"{probe['name']}: {st['method']} {st['path']} -> {last[0]} {last[3][:120]}"
            )
        for name, path in st.get("save", {}).items():
            got = ex.lookup(last[2], path)
            if got is not ex.MISSING:
                saved[name] = got
        for e in st.get(
            "require", []
        ):  # a precondition of the capability (e.g. thinking is produced when on)
            if m := ex.check(hc._sub(e, saved), last[0], last[1], last[2], last[3]):
                return False, f"precondition: {m}"[:200]
    status, headers, body, text = last
    bad = [
        m
        for e in probe["success"]
        if (m := ex.check(hc._sub(e, saved), status, headers, body, text))
    ]
    return not bad, "; ".join(bad)[:200]


def run(cell: Cell, ctx: Ctx) -> Outcome | None:
    c = w.card(ctx)
    rows, bad = [], []
    traits = set((ctx.model or {}).get("traits", ()))
    for pr in cell.params["probe"]:
        if pr.get("trait") and pr["trait"] not in traits:
            rows.append([pr["name"], None, f"skipped: model lacks trait {pr['trait']}"])
            continue
        want = claimed(c, pr)
        got, why = measured(ctx, pr)
        rows.append([pr["name"], want, got])
        if want and not got:
            bad.append(
                f"{pr['name']}: the card claims it ({pr['flag']}) but the probe failed: {why}"
            )
        elif got and not want:
            bad.append(
                f"{pr['name']}: the probe works but the card does not claim it ({pr['flag']})"
            )
    if bad:
        raise Fail("; ".join(bad))
    return Outcome(evidence={"claimed_x_measured": rows})


register("card_probe", run, validate)
