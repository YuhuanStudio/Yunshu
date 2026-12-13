"""SPEC-31: markdown tables from the window jsonl files (cells, recall, powermetrics note) for rsi/READY-S31.md."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def load(paths: list[str]) -> list[dict]:
    rows: list[dict] = []
    for p in paths:
        for line in Path(p).read_text().splitlines():
            if line.strip():
                rows.append({**json.loads(line), "_file": Path(p).name})
    return rows


def fmt(v, nd=3):
    return "" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def quality(q: dict | None) -> str:
    if not q:
        return ""
    keys = (
        "cos_min",
        "cos_mean",
        "top1_same",
        "top3_set_same",
        "order_same",
        "spearman",
        "logit_pearson",
        "logit_abs_diff_mean",
        "cer",
    )
    return " ".join(f"{k}={q[k]}" for k in keys if k in q)


def cell_table(rows: list[dict]) -> str:
    out = [
        "| job | arm | c | aux p50 / p95 s | calls | Qwen4 tok/s alone -> during | kept | worst gap ms (alone p95) | CPU s/call | quality |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        if "cell" not in r:
            continue
        if not r.get("ok"):
            out.append(
                f"| {r['_file']} | {r.get('cell')} | | FAILED: {r.get('error', '')[:80]} | | | | | | |"
            )
            continue
        out.append(
            f"| {r['_file'].replace('win-', '').replace('.jsonl', '')} | {r['arm']} | {r['conc']} | {fmt(r.get('aux_p50_s'))} / {fmt(r.get('aux_p95_s'))} | {r.get('calls')} | "
            f"{fmt(r.get('llm_alone_tps'), 1)} -> {fmt(r.get('llm_during_tps'), 1)} | {fmt(r.get('llm_kept'), 2)} | "
            f"{fmt(r.get('max_gap_during_ms'), 0)} ({fmt(r.get('p95_gap_alone_ms'), 0)}) | {fmt(r.get('cpu_s_per_call'), 4)} | {quality(r.get('quality'))} |"
        )
    return "\n".join(out)


def recall_table(rows: list[dict]) -> str:
    out = []
    for r in rows:
        if r.get("step") != "recall" or "chunks" not in r:
            continue
        out += [
            f"recall@10 over {r['chunks']} chunks, {r['queries']} queries (embedding {r.get('ane_embed_s')} s):",
            "",
        ]
        out += [
            "| path vs the GPU path (batch 32) | recall@10 | top-1 same | cos min | cos mean |",
            "|---|---|---|---|---|",
        ]
        for k in ("gpu_batch5_vs_batch32", "ane_vs_gpu"):
            if k in r:
                d = r[k]
                out.append(
                    f"| {k} | {d['recall@10']} | {d['top1_same']} | {d['cos_min']} | {d['cos_mean']} |"
                )
    return "\n".join(out)


def main(argv: list[str]) -> int:
    rows = load(argv[1:])
    print(cell_table(rows))
    print()
    print(recall_table(rows))
    for r in rows:
        if r.get("step") == "powermetrics":
            print(
                f"\npowermetrics ({r['_file']}): readable={r.get('readable')} {r.get('why', '')}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
