"""SPEC-28: render the step-1 JSONL cells as a markdown table (fail closed: a failed cell is a row, never dropped)."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def f(v, nd=2):
    return "-" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def main(paths: list[str]) -> int:
    print(
        "| cell | ok | aux alone p50/p95 s | aux loaded p50/p95 s | LLM alone tok/s | LLM during tok/s | kept | max decode gap ms (alone p95) | contended | notes |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    for p in paths:
        for line in Path(p).read_text().splitlines():
            d = json.loads(line)
            if "cell" not in d:
                continue
            if not d.get("ok"):
                print(
                    f"| {d['cell']} | FAIL | | | | | | | | {d.get('error', '')[:80]} |"
                )
                continue
            kept = d.get("llm_kept")
            print(
                f"| {d['cell']} | ok | {f(d.get('aux_alone_p50_s'), 3)} / {f(d.get('aux_alone_p95_s'), 3)} | "
                f"{f(d.get('aux_loaded_p50_s'), 3)} / {f(d.get('aux_loaded_p95_s'), 3)} | {f(d.get('llm_alone_tps'), 1)} | "
                f"{f(d.get('llm_during_tps'), 1)} | {f(kept * 100 if kept is not None else None, 0)}% | "
                f"{f(d.get('max_gap_during_ms'), 0)} ({f(d.get('p95_gap_alone_ms'), 0)}) | {d.get('contended')} | "
                f"load {f(d.get('load_s'), 1)} s; quality {json.dumps((d.get('quality_loaded') or [{}])[0])[:70]} |"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
