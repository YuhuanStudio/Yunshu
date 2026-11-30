"""Offline replay of the prompt-copy drafter over recorded requests (CPU only).

    python scripts/research/copy_sim.py census.json [--model-ms 47.5] [--copy-ms "2:40,6:41,8:51"] [--model-tpr 3.1]

For each recorded request (copy_census.py: prompt + generated token ids) a round loop runs the real ``CopyDrafter`` against the known
continuation: a model round commits ``--model-tpr`` tokens (the observed average of the traced model rounds), a copy round commits the
verified prefix of its proposal plus one. Configurations vary the gates that decide when a copy is proposed. Rounds and estimated ms
per request come out for each; the model's own tokens per round is assumed constant (a copy-heavy span may well have a higher one, so
the gain of any copy setting is, if anything, overstated there). A counterfactual from recorded text, not a served measurement.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

# the drafter file alone (no engine package import: this script is CPU-only and must not pull MLX in)
_spec = importlib.util.spec_from_file_location(
    "yunshu_copy_drafter",
    Path(__file__).resolve().parents[2] / "python/yunshu_engine/copy_drafter.py",
)
_mod = importlib.util.module_from_spec(_spec)
sys.modules["yunshu_copy_drafter"] = _mod  # dataclasses resolve the module by name
_spec.loader.exec_module(_mod)
CopyConfig, CopyDrafter = _mod.CopyConfig, _mod.CopyDrafter

VARIANTS = {
    "served (min 12, conf 24, gain gate, backoff 16)": dict(min_match=12),
    "min 8": dict(min_match=8),
    "min 6": dict(min_match=6),
    "min 12, no gain gate": dict(min_match=12, benefit_ratio=0.0),
    "min 6, no gain gate": dict(min_match=6, benefit_ratio=0.0),
    "min 12, confident 12": dict(min_match=12, confident_match=12),
    "min 12, backoff cap 2": dict(min_match=12, backoff_cap=2),
    "min 8, confident 12, no gain gate, backoff 2": dict(
        min_match=8, confident_match=12, benefit_ratio=0.0, backoff_cap=2
    ),
    "min 12, first_width 7": dict(min_match=12, first_width=7),
}


def simulate(
    prompt: list[int],
    gen: list[int],
    cfg: CopyConfig,
    depth: int,
    model_tpr: float,
    model_ms: float,
    copy_ms,
) -> dict:
    drafter = CopyDrafter(cfg, max_draft=depth)
    drafter.extend(prompt)
    p, rounds, copy_rounds, ms, accepted, proposed = 0, 0, 0, 0.0, 0, 0
    credit = 0.0  # fractional model tokens carried between rounds
    while p < len(gen):
        run = drafter.draft(depth)
        if run:
            acc = 0
            while acc < len(run) and p + acc < len(gen) and gen[p + acc] == run[acc]:
                acc += 1
            new = gen[p : p + acc + 1]
            drafter.observe_copy(len(run), acc)
            copy_rounds += 1
            proposed += len(run)
            accepted += acc
            ms += float(np.interp(len(run) + 1, *copy_ms))
        else:
            credit += model_tpr
            n = int(credit)
            credit -= n
            n = max(1, n)
            new = gen[p : p + n]
            drafter.observe_model(len(new))
            ms += model_ms
        drafter.extend(new)
        p += len(new)
        rounds += 1
    return dict(
        rounds=rounds,
        copy_rounds=copy_rounds,
        proposed=proposed,
        accepted=accepted,
        tokens=len(gen),
        tpr=round(len(gen) / rounds, 3),
        ms=round(ms, 1),
        tok_s=round(len(gen) / ms * 1000, 1),
    )


def model_tpr_of(records: list[dict]) -> float:
    """Average tokens a non-copy round committed, from the traced rows' generated-count steps."""
    by_row: dict = {}
    for r in records:
        if r["kind"] == "round":
            by_row.setdefault(r["row"], []).append(r)
    vals = []
    for rs in by_row.values():
        for a, b in zip(rs, rs[1:], strict=False):
            if a["run_len"] == 0 and b["gen"] > a["gen"]:
                vals.append(b["gen"] - a["gen"])
    return float(np.mean(vals)) if vals else 3.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("census")
    ap.add_argument("--model-ms", type=float, default=47.5)
    ap.add_argument(
        "--copy-ms", default="2:40,6:41,8:51", help="verify rows:ms of a copy round"
    )
    ap.add_argument("--model-tpr", type=float)
    ap.add_argument("--depth", type=int)
    a = ap.parse_args()
    doc = json.loads(Path(a.census).read_text())
    recs = doc["records"]
    ctxs = [r for r in recs if r["kind"] == "context"]
    if not ctxs:
        sys.exit("no context records")
    tpr = a.model_tpr or model_tpr_of(recs)
    pairs = sorted(
        (int(x.split(":")[0]), float(x.split(":")[1])) for x in a.copy_ms.split(",")
    )
    xs, ys = zip(*pairs, strict=True)
    depth = a.depth or ctxs[0]["depth"]
    print(
        f"model tokens/round (traced, non-copy rounds) {tpr:.2f}; depth {depth}; {len(ctxs)} requests"
    )
    base = CopyConfig()
    for name, kw in VARIANTS.items():
        tot = dict(rounds=0, copy_rounds=0, tokens=0, ms=0.0)
        for c in ctxs:
            ids, n = c["context"], c["prompt_len"]
            res = simulate(
                ids[:n],
                ids[n:],
                dataclasses.replace(base, **kw),
                depth,
                tpr,
                a.model_ms,
                (xs, ys),
            )
            for k in tot:
                tot[k] += res[k]
        print(
            f"{name:52s} tokens/round {tot['tokens'] / tot['rounds']:.2f}  copy rounds {tot['copy_rounds']:4d}/{tot['rounds']:4d}  est {tot['tokens'] / tot['ms'] * 1000:.1f} tok/s"
        )
    off = sum(len(c["context"]) - c["prompt_len"] for c in ctxs)
    print(
        f"no copy: tokens/round {tpr:.2f}  est {tpr / a.model_ms * 1000:.1f} tok/s  ({off} tokens)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
