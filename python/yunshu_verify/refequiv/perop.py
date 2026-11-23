"""M31: per-op GPU time of one captured decode round (and of the prefill span), from command-buffer GPUStartTime / GPUEndTime.

The worker runs with ``MLX_MAX_OPS_PER_BUFFER=1`` so every command buffer holds one MLX op; the interposer records each buffer's GPU interval
(``metalrt_cap_dump_cbs``) and the dispatch index range it encoded, and the dispatch names of the trace name the op. The times are the GPU's
own, per op, with no overlap between ops (a one-op-per-buffer schedule is slower than the served one): they attribute time, they are not the
served round time. Pure parsing and aggregation are unit-tested; the job is ``python -m yunshu_verify.refequiv.perop``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import cast

from . import trace_diff as td

ENV = {"MLX_MAX_OPS_PER_BUFFER": "1"}


def parse_cbs(text: str) -> list[tuple[int, int, float, float]]:
    """(first, last, start_us, end_us) per command buffer; a malformed line raises ValueError (fail closed)."""
    out = []
    for n, line in enumerate(text.splitlines(), 1):
        if not line:
            continue
        f = line.split("\t")
        if len(f) != 4:
            raise ValueError(f"cb line {n}: {len(f)} fields, want 4: {line[:80]!r}")
        out.append((int(f[0]), int(f[1]), float(f[2]), float(f[3])))
    return out


def per_op(trace_text: str, cbs_text: str) -> dict:
    """{ops, cbs, unfinished, gpu_us, by_kernel: {name: {ops, gpu_us}}, top}: a buffer's GPU time goes to the kernel names it encoded (split
    evenly when it holds several). ``unfinished`` counts buffers whose handler never ran (the result is then not complete)."""
    names = [d.name for d in td.parse_dump(trace_text)]
    cbs = parse_cbs(cbs_text)
    by: dict[str, list[float]] = defaultdict(lambda: [0, 0.0])
    total, unfinished = 0.0, 0
    for first, last, s, e in cbs:
        if s < 0:
            unfinished += 1
            continue
        ks = names[first:last]
        if not ks:
            continue
        us = max(0.0, e - s)
        total += us
        for k in ks:
            by[k][0] += 1
            by[k][1] += us / len(ks)
    rows = {k: {"ops": int(v[0]), "gpu_us": round(v[1], 2)} for k, v in by.items()}
    top = sorted(rows.items(), key=lambda kv: -kv[1]["gpu_us"])[:12]
    return {
        "ops": sum(r["ops"] for r in rows.values()),
        "cbs": len(cbs),
        "unfinished": unfinished,
        "gpu_us": round(total, 1),
        "by_kernel": rows,
        "top": [(k, v["gpu_us"]) for k, v in top],
    }


# Noise floor of the same engine measured twice (27B mtp 1K decode A/A, 19 kernels >= 500 us: largest per-kernel move 3.5 %, whole decode 1.3 %).
NOISE_PCT = 5.0
NOISE_MIN_US = 500.0


def diff(base: dict, cand: dict, top: int = 12) -> list[dict]:
    """The kernels whose summed GPU time moved most between two trees (a kernel only on one side counts as 0 on the other)."""
    keys = set(base["by_kernel"]) | set(cand["by_kernel"])
    rows = []
    for k in keys:
        b = base["by_kernel"].get(k, {"ops": 0, "gpu_us": 0.0})
        c = cand["by_kernel"].get(k, {"ops": 0, "gpu_us": 0.0})
        rows.append(
            {
                "kernel": k,
                "base_us": b["gpu_us"],
                "cand_us": c["gpu_us"],
                "delta_us": round(c["gpu_us"] - b["gpu_us"], 2),
                "base_ops": b["ops"],
                "cand_ops": c["ops"],
                "real": _real(b, c),
            }
        )
    rows.sort(key=lambda r: (-abs(r["delta_us"]), r["kernel"]))
    return rows[:top]


def _real(b: dict, c: dict) -> bool:
    """A move beyond the A/A floor, or a kernel whose launch count changed (counts are exact, never noise)."""
    if b["ops"] != c["ops"]:
        return True
    return cast(
        "bool",
        abs(c["gpu_us"] - b["gpu_us"])
        >= max(NOISE_MIN_US * NOISE_PCT / 100, b["gpu_us"] * NOISE_PCT / 100),
    )


def describe(res: dict) -> str:
    lines = []
    for what in ("decode", "prefill"):
        r = res.get(what)
        if not r:
            continue
        lines.append(
            f"[{what}] {r['ops']} ops in {r['cbs']} buffers, {r['gpu_us']:.0f} us GPU ({r['unfinished']} unfinished)"
        )
        lines += [f"  {us:10.1f} us  {k[:90]}" for k, us in r["top"][:8]]
    return "\n".join(lines)


def profile_tree(
    tree: str, model: str, mode: str, ctx: int, outdir: Path, spawn=None
) -> dict:
    """One worker on ``tree`` with one op per buffer: the per-op GPU time of its decode round and prefill span."""
    from . import runner

    outdir.mkdir(parents=True, exist_ok=True)
    w = (spawn or runner.Worker)(
        tree, model, mode, ctx, outdir / f"perop-{mode}.log", extra_env=ENV
    )
    try:
        r = w.ready
        out = {}
        for what in ("decode", "prefill"):
            if not r.get(f"{what}_cbs"):
                raise RuntimeError(
                    f"{what}: the interposer build has no metalrt_cap_dump_cbs (rebuild scripts/research/metalrt_trace.mm)"
                )
            out[what] = per_op(r[f"{what}_trace"], r[f"{what}_cbs"])
        return out
    finally:
        w.quit()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--tree",
        action="append",
        required=True,
        help="a checkout; twice = base then cand (one worker at a time)",
    )
    ap.add_argument("--model", required=True, help="checkpoint directory")
    ap.add_argument("--mode", choices=("mtp", "dflash", "plain"), default="mtp")
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    res = {"trees": a.tree, "mode": a.mode, "ctx": a.ctx, "profiles": []}
    for t in a.tree:
        p = profile_tree(
            t, a.model, a.mode, a.ctx, a.out.parent / (a.out.stem + "-logs")
        )
        res["profiles"].append(p)
        print(f"tree {t}\n{describe(p)}", flush=True)
        a.out.write_text(json.dumps(res, indent=1))
    if len(a.tree) == 2:
        res["decode_diff"] = diff(
            res["profiles"][0]["decode"], res["profiles"][1]["decode"]
        )
        a.out.write_text(json.dumps(res, indent=1))
        for r in res["decode_diff"][:8]:
            print(
                f"  {r['delta_us']:+10.1f} us  {r['kernel'][:80]}  ({r['base_ops']} -> {r['cand_ops']} ops)",
                flush=True,
            )
    try:  # the per-kernel numbers join the results store (the verdict does not depend on it)
        from ..store import ResultStore
        from ..store import runs as run_tables

        st = ResultStore()
        run_tables.ingest_perop(st.db, a.out.stem, res)
        st.db.commit()
        st.close()
    except Exception as exc:  # noqa: BLE001
        print(f"results store: per-kernel timing not recorded ({exc})", file=sys.stderr)
    return (
        1
        if any(
            p[w]["unfinished"] for p in res["profiles"] for w in ("decode", "prefill")
        )
        else 0
    )


if __name__ == "__main__":
    sys.exit(main())
