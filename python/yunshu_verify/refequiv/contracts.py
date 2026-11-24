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

from . import cost, perop
from . import trace_diff as td

SCHEMA = 1
# (catalog id, worker mode): the models the contract covers. qwen3-8b is not in the catalog and no checkpoint of it is on the bench disks; the
# dense Qwen3 contract is carried by qwen3-1.7b-4bit (the same dense layer, a smaller width).
ROWS: tuple[tuple[str, str], ...] = (
    ("qwen3.8-27b-oq4e-mtp", "mtp"),
    ("qwen3.8-27b-oq4e-mtp", "dflash"),
    ("qwen3.8-flash-next-oq2.5e-mtp", "mtp"),
    ("gemma-4-e4b-it-bf16", "plain"),
    ("glm-5.3", "plain"),
    ("deepseek-v4-flash", "plain"),
    ("qwen2.5-7b-instruct-4bit", "plain"),
    ("qwen3-1.7b-4bit", "plain"),
)
DISPATCH_SLACK = 0.0  # a launch count is exact: no slack. A deliberate change re-baselines with --write and says why in the commit
GPU_TOL_PCT = 10.0  # perop's A/A noise floor is 5 % per kernel / 1.3 % per round; 10 % keeps a loaded machine from failing a night
BYTES_TOL_PCT = 5.0  # bound bytes grow with the allocated KV capacity, which varies a little with the prompt


def key(model: str, mode: str) -> str:
    return f"{model}:{mode}"


def span_row(trace: str, bytes_text: str, cbs: str) -> dict:
    """Dispatches, bound bytes, GPU microseconds and the byte-roofline share of one captured window."""
    names = [d.name for d in td.parse_dump(trace)]
    lines = cost.parse_bytes(bytes_text)
    c = cost.round_cost(names, lines)
    g = perop.per_op(trace, cbs)
    gpu = g["gpu_us"]
    return {
        "dispatches": c["dispatches"],
        "bytes": c["bytes"],
        "predicted_us": c["predicted_us"],
        "gpu_us": gpu,
        "unfinished": g["unfinished"],
        "roofline_pct": round(100.0 * c["predicted_us"] / gpu, 1) if gpu > 0 else None,
        "top_gpu": [[k, round(v, 1)] for k, v in g["top"][:5]],
    }


def row_from_ready(ready: dict) -> dict:
    """The contract row of one worker's ``ready`` (fails closed when a dump the model needs is missing)."""
    out = {"mode": ready["mode"], "ctx": ready["ctx"]}
    for what in ("decode", "prefill"):
        for k in (f"{what}_trace", f"{what}_bytes", f"{what}_cbs"):
            if not ready.get(k):
                raise RuntimeError(f"{k}: empty (the interposer build lacks the export, or nothing was captured)")
        out[what] = span_row(ready[f"{what}_trace"], ready[f"{what}_bytes"], ready[f"{what}_cbs"])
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
        out.append(f"decode dispatches {d['dispatches']} > budget {b['decode_dispatches']}")
    if p["dispatches"] > b["prefill_dispatches"] * (1 + DISPATCH_SLACK):
        out.append(f"prefill dispatches {p['dispatches']} > budget {b['prefill_dispatches']}")
    if d["gpu_us"] > b["decode_gpu_us"]:
        out.append(f"decode GPU {d['gpu_us']:.0f} us > budget {b['decode_gpu_us']:.0f} us")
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
        out.append(f"decode dispatches {m['dispatches']} -> {fresh['decode']['dispatches']}")
    return out


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def problems(doc: dict) -> list[str]:
    """Structural faults of a BLOCK_CONTRACTS file (T0): every row has its measurement and a budget that is not below it."""
    out = []
    if doc.get("schema") != SCHEMA:
        out.append(f"schema {doc.get('schema')!r}, want {SCHEMA}")
    for k, c in sorted((doc.get("rows") or {}).items()):
        try:
            m, b = c["measured"]["decode"], c["budget"]
            if b["decode_dispatches"] < m["dispatches"] or b["decode_gpu_us"] < m["gpu_us"] or b["decode_bytes"] < m["bytes"]:
                out.append(f"{k}: budget below its own measurement")
            if c["measured"]["prefill"]["dispatches"] > b["prefill_dispatches"]:
                out.append(f"{k}: prefill budget below its own measurement")
        except (KeyError, TypeError) as e:
            out.append(f"{k}: malformed ({e!r})")
    return out


def capture(tree: str, model: str, mode: str, ctx: int, logdir: Path, spawn=None) -> dict:
    """One worker with one op per command buffer on ``tree``: the contract row of ``model`` in ``mode``."""
    from . import runner

    logdir.mkdir(parents=True, exist_ok=True)
    w = (spawn or runner.Worker)(tree, model, mode, ctx, logdir / f"contract-{mode}.log", extra_env=perop.ENV)
    try:
        return row_from_ready(w.ready)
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
    print(f"{a.mode}: decode {d['dispatches']} dispatches, {d['gpu_us']:.0f} us GPU, {d['bytes'] / 1e9:.2f} GB bound, roofline {d['roofline_pct']} %", flush=True)
    return 1 if d["unfinished"] or row["prefill"]["unfinished"] else 0


if __name__ == "__main__":
    sys.exit(main())
