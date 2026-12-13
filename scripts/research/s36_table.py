"""SPEC-36 table (CPU only): merge the window cells (slice 0 = base, slice 40 = cand), the accuracy score and the identity runs
into one per-model markdown table.

Usage: python s36_table.py --windows base.jsonl,cand.jsonl[,...] --score score.txt --identity identity-a.jsonl,identity-b.jsonl
Inputs are the jsonl files the jobs wrote (window records carry ``sets``; the score file is ``s36_asr.py score`` output).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ORDER = ["whisper-small", "whisper-large-v3", "qwen3-asr", "cohere-2", "cohere-2-nano"]


def load(paths: str) -> list[dict]:
    rows: list[dict] = []
    for p in [x for x in paths.split(",") if x]:
        for line in Path(p).read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


def slice_of(rec: dict) -> int:
    for s in rec.get("sets", []):
        if s.startswith("YUNSHU_AUX_SLICE_MS="):
            return int(float(s.split("=", 1)[1]))
    return 40


def window_table(rows: list[dict]) -> dict:
    """{(model, clip, conc, slice_ms): record} of the ok window cells."""
    out: dict = {}
    for r in rows:
        if not r.get("ok") or "cell" not in r:
            continue
        kind, model, clip, c = r["cell"].split(":")
        if kind != "asr":
            continue
        out[(model, clip, int(c[1:]), slice_of(r))] = r
    return out


def fmt(x, d=0) -> str:
    return "-" if x is None else f"{x:.{d}f}"


def render(win: dict, score: dict, ident: dict) -> str:
    lines = [
        "| model | clip | WER libri / CER zh | RTF alone (sliced) | worst gap c1 / c2 ms (unsliced -> sliced) | Qwen4 kept c1 / c2 % (unsliced -> sliced) | transcripts sliced = unsliced |",
        "|---|---|---|---|---|---|---|",
    ]
    for model in ORDER:
        for clip in ("10s", "70s"):
            cell = {
                (conc, ms): win.get((model, clip, conc, ms))
                for conc in (1, 2)
                for ms in (0, 40)
            }
            if not any(cell.values()):
                continue

            def g(conc, ms, key):
                r = cell.get((conc, ms))
                return None if r is None else r.get(key)

            gap = " / ".join(
                f"{fmt(g(c, 0, 'max_gap_during_ms'))} -> {fmt(g(c, 40, 'max_gap_during_ms'))}"
                for c in (1, 2)
            )
            kept = " / ".join(
                f"{fmt(None if g(c, 0, 'llm_kept') is None else 100 * g(c, 0, 'llm_kept'))} -> "
                f"{fmt(None if g(c, 40, 'llm_kept') is None else 100 * g(c, 40, 'llm_kept'))}"
                for c in (1, 2)
            )
            s = score.get(model, {})
            wer = f"{fmt(s.get('libri'), 2)} / {fmt(s.get('zh'), 2)}" if s else "-"
            rtf = fmt(s.get("rtf40"), 3) if s else "-"
            same = ident.get(model, {}).get("same", "-")
            lines.append(
                f"| {model} | {clip} | {wer} | {rtf} | {gap} | {kept} | {same} |"
            )
    return "\n".join(lines)


def parse_score(path: str) -> dict:
    out: dict = {}
    if not path:
        return out
    for line in Path(path).read_text().splitlines():
        if not line.startswith("{"):
            continue
        r = json.loads(line)
        if "metric" in r and r.get("slice_ms") == 40:
            d = out.setdefault(r["model"], {})
            d["zh" if r["set"] == "zh" else "libri"] = 100 * r["rate"]
            if r["set"] == "libri":
                d["rtf40"] = r["rtf"]
    return out


def parse_identity(paths: str) -> dict:
    out: dict = {}
    for r in load(paths):
        if "same_text" in r:
            d = out.setdefault(r["model"], {"n": 0, "ok": 0})
            d["n"] += 1
            d["ok"] += bool(r["same_text"])
    return {m: {"same": f"{d['ok']}/{d['n']}"} for m, d in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", default="")
    ap.add_argument("--score", default="")
    ap.add_argument("--identity", default="")
    a = ap.parse_args()
    print(
        render(
            window_table(load(a.windows)),
            parse_score(a.score),
            parse_identity(a.identity),
        )
    )


if __name__ == "__main__":
    main()
