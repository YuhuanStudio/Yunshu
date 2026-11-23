"""``op_parity``: a kernel's output against a stock reference (``opparity.OPS``), in process, no served model.

    [cell.op_parity_attn_prefill]
    kind = "op_parity"
    op = "attn_prefill"
    covers = ["kernel:attn_prefill"]

The op builds fixed random inputs, runs the kernel and the reference, and the cell FAILs when any case misses its bound (bit-identical or NMSE).
A device that cannot run the kernel is N/A with the reason named (the op is proven on the device class it names, see opparity).
"""

from __future__ import annotations

from .. import opparity
from ..spec import Cell
from . import Ctx, Fail, Outcome, register


def validate(cell: Cell) -> None:
    op = cell.params.get("op")
    if op not in opparity.OPS:
        raise ValueError(f"op_parity needs `op` in {sorted(opparity.OPS)}, got {op!r}")


def run(cell: Cell, ctx: Ctx) -> Outcome | None:
    name = cell.params["op"]
    try:
        cases = opparity.OPS[name]()
    except opparity.Unsupported as exc:
        return Outcome(
            "N/A", [f"{name}: {exc}"]
        )  # not applicable on this device: the op is proven on the device class it names
    if not cases:
        raise Fail(f"{name}: the op produced no case")
    rows = [opparity.compare(c) for c in cases]
    bad = [r for r in rows if not r["ok"]]
    if bad:
        raise Fail(
            f"{len(bad)}/{len(rows)} cases out of bound: "
            + "; ".join(
                f"{r['case']}: nmse {r['nmse']:.3g} bit_equal={r['bit_equal']} bound {r['bound']}{' ' + str(r['info']) if r.get('info') else ''}"
                for r in bad
            )
            + " | all: "
            + ", ".join(
                f"{r['case']}={'ok' if r['ok'] else 'BAD'}{' ' + str(r['info']) if r.get('info') else ''}"
                for r in rows
            )
        )
    return Outcome(
        "PASS",
        [],
        [
            {"name": f"{name}.{r['case']}.nmse", "value": r["nmse"], "unit": "nmse"}
            for r in rows
        ],
        {"op": name, "cases": rows},
    )


register("op_parity", run, validate)
