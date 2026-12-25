"""MS-138: the per-block performance contract. One row per (model, mode): how many Metal dispatches a decode round and a prefill span take, the bytes they
bind, the GPU time they take (one op per command buffer: attribution time, not the served round time) and how close that is to the byte roofline.

``docs/reports/BLOCK_CONTRACTS.json`` holds the measured rows of a pinned commit and the budget each row may not exceed. The T0 check
(``check``, tests/unit/test_block_contracts.py) is pure: a dispatch count is exact (a launch is never noise), so one more dispatch than the budget fails;
GPU time and bytes carry a noise tolerance (perop's A/A floor). The T2 check is ``yunshu-verify contracts --check`` (a gpuq job per row on the M5,
nightly) which captures the rows again and runs the same ``check``. ``--write`` re-baselines the file from a fresh capture.

    python -m yunshu_verify.refequiv.contracts --tree <checkout> --model <checkpoint dir> --mode mtp --out <file.json>   # the job
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import cast

from . import cost, perop
from . import trace_diff as td

SCHEMA = 1
# (catalog id, worker mode): the models the contract covers. qwen3-8b is not in the catalog and no checkpoint of it is on the bench disks; the
# dense Qwen3 contract is carried by tiny-qwen3dense (the same dense layer and QK-norm, random weights, four layers: a
# launch count is structural).
ROWS: tuple[tuple[str, str], ...] = (
    ("qwen3.8-27b-oq4e-mtp", "mtp"),
    ("qwen3.8-27b-oq4e-mtp", "dflash"),
    ("qwen3.8-flash-next-oq2.5e-mtp", "mtp"),
    ("gemma-4-e4b-it-bf16", "plain"),
    ("glm-5.3", "plain"),
    ("deepseek-v4-flash", "plain"),
    ("llama-3.1-8b-instruct-4bit", "plain"),
    ("tiny-qwen3dense", "plain"),
)
# a launch count is exact: no slack. A deliberate change re-baselines with --write and says why in the commit
DISPATCH_SLACK = 0.0
# perop's A/A noise floor is 5 % per kernel / 1.3 % per round; 10 % keeps a loaded machine from failing a night
GPU_TOL_PCT = 10.0
# bound bytes grow with the allocated KV capacity, which varies a little with the prompt
BYTES_TOL_PCT = 5.0


def key(model: str, mode: str) -> str:
    return f"{model}:{mode}"


# rows of one decode round's window (the upper bound of the experts each layer routes to)
DECODE_ROWS = {"plain": 1, "mtp": 2, "dflash": 5}


def moe_shape(model_dir: str | Path) -> tuple[int, int] | None:
    """(n_experts, experts per token) from a checkpoint's config.json (text_config nested or flat), None for a dense model."""
    try:
        cfg = json.loads((Path(model_dir) / "config.json").read_text())
    except (OSError, ValueError):
        return None
    for c in (cfg.get("text_config") or {}, cfg):
        e = (
            c.get("num_experts")
            or c.get("n_routed_experts")
            or c.get("num_local_experts")
        )
        k = c.get("num_experts_per_tok") or c.get("moe_top_k") or c.get("top_k_experts")
        if e and k:
            return int(e), int(k)
    return None


def span_row(
    trace: str, bytes_text: str, cbs: str, routed: float | None = None
) -> dict:
    """Dispatches, bound bytes, GPU microseconds and the byte-roofline share of one captured window. ``routed`` (MoE models): the share of the
    expert weights one round reads; ``roofline_pct`` then prices only those bytes and ``bytes_all_experts`` keeps the bound-range total."""
    names = [d.name for d in td.parse_dump(trace)]
    lines = cost.parse_bytes(bytes_text)
    c = cost.round_cost(names, lines)
    g = perop.per_op(trace, cbs)
    gpu = g["gpu_us"]
    row = {
        "dispatches": c["dispatches"],
        "bytes": c["bytes"],
        "predicted_us": c["predicted_us"],
        "gpu_us": gpu,
        "unfinished": g["unfinished"],
        "roofline_pct": round(100.0 * c["predicted_us"] / gpu, 1) if gpu > 0 else None,
        "top_gpu": [[k, round(v, 1)] for k, v in g["top"][:5]],
    }
    if routed is not None and routed < 1.0:
        r = cost.routed_cost(names, lines, routed)
        row.update(
            {
                "bytes_all_experts": c["bytes"],
                "predicted_all_experts_us": c["predicted_us"],
                "expert_bytes": r["expert_bytes"],
                "routed_fraction": round(routed, 4),
                "bytes": r["bytes"],
                "predicted_us": r["predicted_us"],
                "roofline_pct": round(100.0 * r["predicted_us"] / gpu, 1)
                if gpu > 0
                else None,
            }
        )
    return row


def row_from_ready(ready: dict, moe: tuple[int, int] | None = None) -> dict:
    """The contract row of one worker's ``ready`` (fails closed when a dump the model needs is missing)."""
    out = {"mode": ready["mode"], "ctx": ready["ctx"]}
    for what in ("decode", "prefill"):
        for k in (f"{what}_trace", f"{what}_bytes", f"{what}_cbs"):
            if not ready.get(k):
                raise RuntimeError(
                    f"{k}: empty (the interposer build lacks the export, or nothing was captured)"
                )
        # a decode round routes DECODE_ROWS x top-k experts per layer; a prefill span touches (nearly) all of them: its bytes stay as bound
        frac = (
            cost.routed_fraction(moe[0], moe[1], DECODE_ROWS.get(ready["mode"], 1))
            if moe and what == "decode"
            else None
        )
        out[what] = span_row(
            ready[f"{what}_trace"], ready[f"{what}_bytes"], ready[f"{what}_cbs"], frac
        )
    return out


def baseline(row: dict, commit: str) -> dict:
    """The stored contract of a measured row: the measurement and the budget derived from it."""
    d, p = row["decode"], row["prefill"]
    return {
        "mode": row["mode"], "ctx": row["ctx"], "commit": commit, "measured": {"decode": d, "prefill": p},
        "budget": {
            "decode_dispatches": d["dispatches"], "prefill_dispatches": p["dispatches"],
            "decode_gpu_us": round(d["gpu_us"] * (1 + GPU_TOL_PCT / 100), 1), "decode_bytes": math.ceil(d["bytes"] * (1 + BYTES_TOL_PCT / 100)),
        },
    }  # fmt: skip


def check(contract: dict, fresh: dict) -> list[str]:
    """The reasons a freshly captured row breaks its stored contract ([] = holds). A count over its budget is exact; time and bytes carry tolerance."""
    b = contract["budget"]
    out = []
    d, p = fresh["decode"], fresh["prefill"]
    if d["dispatches"] > b["decode_dispatches"] * (1 + DISPATCH_SLACK):
        out.append(
            f"decode dispatches {d['dispatches']} > budget {b['decode_dispatches']}"
        )
    if p["dispatches"] > b["prefill_dispatches"] * (1 + DISPATCH_SLACK):
        out.append(
            f"prefill dispatches {p['dispatches']} > budget {b['prefill_dispatches']}"
        )
    if d["gpu_us"] > b["decode_gpu_us"]:
        out.append(
            f"decode GPU {d['gpu_us']:.0f} us > budget {b['decode_gpu_us']:.0f} us"
        )
    if d["bytes"] > b["decode_bytes"]:
        out.append(f"decode bound bytes {d['bytes']} > budget {b['decode_bytes']}")
    if d.get("unfinished") or p.get("unfinished"):
        out.append("a command buffer never finished: the GPU time is not complete")
    return out


def improvements(contract: dict, fresh: dict) -> list[str]:
    """A round that got cheaper than its budget by more than the tolerance (a reason to re-baseline, so the budget keeps biting)."""
    m = contract["measured"]["decode"]
    out = []
    if fresh["decode"]["dispatches"] < m["dispatches"]:
        out.append(
            f"decode dispatches {m['dispatches']} -> {fresh['decode']['dispatches']}"
        )
    return out


def load(path: Path) -> dict:
    return cast(dict, json.loads(path.read_text()))


def problems(doc: dict) -> list[str]:
    """Structural faults of a BLOCK_CONTRACTS file (T0): every row has its measurement and a budget that is not below it."""
    out = []
    if doc.get("schema") != SCHEMA:
        out.append(f"schema {doc.get('schema')!r}, want {SCHEMA}")
    for k, c in sorted((doc.get("rows") or {}).items()):
        try:
            m, b = c["measured"]["decode"], c["budget"]
            if (
                b["decode_dispatches"] < m["dispatches"]
                or b["decode_gpu_us"] < m["gpu_us"]
                or b["decode_bytes"] < m["bytes"]
            ):
                out.append(f"{k}: budget below its own measurement")
            if c["measured"]["prefill"]["dispatches"] > b["prefill_dispatches"]:
                out.append(f"{k}: prefill budget below its own measurement")
        except (KeyError, TypeError) as e:
            out.append(f"{k}: malformed ({e!r})")
    return out


def capture(
    tree: str, model: str, mode: str, ctx: int, logdir: Path, spawn=None
) -> dict:
    """One worker with one op per command buffer on ``tree``: the contract row of ``model`` in ``mode``."""
    from . import runner

    logdir.mkdir(parents=True, exist_ok=True)
    w = (spawn or runner.Worker)(
        tree, model, mode, ctx, logdir / f"contract-{mode}.log", extra_env=perop.ENV
    )
    try:
        return row_from_ready(w.ready, moe_shape(model))
    finally:
        w.quit()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tree", required=True)
    ap.add_argument("--model", required=True, help="checkpoint directory")
    ap.add_argument("--mode", choices=("mtp", "dflash", "plain"), default="plain")
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    row = capture(a.tree, a.model, a.mode, a.ctx, a.out.parent / (a.out.stem + "-logs"))
    a.out.write_text(json.dumps(row, indent=1))
    d = row["decode"]
    print(
        f"{a.mode}: decode {d['dispatches']} dispatches, {d['gpu_us']:.0f} us GPU, {d['bytes'] / 1e9:.2f} GB bound, roofline {d['roofline_pct']} %",
        flush=True,
    )
    return 1 if d["unfinished"] or row["prefill"]["unfinished"] else 0


if __name__ == "__main__":
    sys.exit(main())
