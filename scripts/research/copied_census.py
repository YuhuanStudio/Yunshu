"""CPU-only census of stored decode replies; writes auditable per-reply CSV and a prompt table.

No generation, network, or model weights. Supply a checkpoint tokenizer and finished JSONL
roots. Historical records without messages may name a stored prompt_file, or use the
explicit --prompt-root KIND-CTX.txt convention (reported as a reconstructed prompt).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from yunshu_verify.copied import approximate, local_tokenizer, measure, unknown  # noqa: E402


def stored_prompt(row: dict, prompt_root: Path | None) -> tuple[str | None, str]:
    if isinstance(row.get("prompt_text"), str):
        return row["prompt_text"], "stored request"
    if row.get("part") != "corpus" and isinstance(row.get("prompt"), str):
        return row["prompt"], "stored request"
    messages = row.get("messages") or (row.get("request") or {}).get("messages")
    if messages and all(isinstance(m.get("content"), str) for m in messages):
        return "\n".join(m["content"] for m in messages), "stored request messages"
    source = row.get("prompt_file")
    candidates = [Path(source)] if source else []
    if prompt_root is not None:
        if source:
            candidates.append(prompt_root / Path(source).name)
        elif row.get("kind") and row.get("ctx"):
            candidates.append(prompt_root / f"{row['kind']}-{row['ctx']}.txt")
    for path in candidates:
        if path.is_file():
            if (
                row.get("prompt_file_sha256")
                and hashlib.sha256(path.read_bytes()).hexdigest()
                != row["prompt_file_sha256"]
            ):
                continue
            return (
                path.read_text(),
                f"reconstructed from stored file {path} (request suffix/template not retained)",
            )
    return None, "prompt text unavailable"


def census_row(
    row: dict, tokenizer, prompt_root: Path | None, cold_reply: str | None = None
) -> dict:
    prompt, provenance = stored_prompt(row, prompt_root)
    if row.get("phase") in ("turn2", "fu") and provenance.startswith("reconstructed"):
        if cold_reply is None:
            prompt, provenance = None, "follow-up prompt/cold reply unavailable"
        else:
            prompt += (
                "\n" + cold_reply + "\nContinue with the next part, at the same length."
            )
    reply = next(
        (
            row[k]
            for k in ("reply_text", "text", "_text", "reply")
            if isinstance(row.get(k), str)
        ),
        None,
    )
    # Do not pass off a truncated preview or a missing reasoning stream as the whole reply.
    if row.get("reasoning_chars", 0) and "reply_text" not in row:
        reply = None
    result = measure(
        prompt,
        reply,
        prompt_ids=row.get("prompt_ids"),
        reply_ids=row.get("reply_ids"),
        tokenizer=tokenizer,
    )
    if result["copied"] == unknown:
        provenance += "; reply text/IDs unavailable" if reply is None else ""
    encoded = (
        tokenizer.encode(reply, add_special_tokens=False)
        if reply and tokenizer is not None
        else []
    )
    return {
        **result,
        "prompt_source": provenance,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()
        if prompt is not None
        else "",
        "reply_tokens": len(encoded.ids if hasattr(encoded, "ids") else encoded),
    }


def run(inputs: list[Path], model: str, prompt_root: Path | None) -> list[dict]:
    tokenizer = local_tokenizer(model)
    if tokenizer is None:
        raise ValueError(f"no local tokenizer.json: {model}")
    paths = sorted(
        {
            p
            for root in inputs
            for p in (root.rglob("*.jsonl") if root.is_dir() else [root])
        }
    )
    out = []
    for path in paths:
        checkpoint = model
        cold_replies = {}
        with path.open(errors="replace") as source:
            for line_no, line in enumerate(source, 1):
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict) and row.get("part") == "session":
                    checkpoint = row.get("checkpoint") or model
                if not isinstance(row, dict) or not (
                    row.get("part") == "decode"
                    or row.get("dec_tps") is not None
                    or row.get("decode_tps") is not None
                ):
                    continue
                key = (row.get("ctx"), row.get("kind"))
                if row.get("phase") == "cold" and isinstance(row.get("text"), str):
                    cold_replies[key] = row["text"]
                row_tokenizer = local_tokenizer(
                    str(row.get("checkpoint") or checkpoint)
                )
                out.append(
                    {
                        "file": str(path),
                        "line": line_no,
                        "engine": row.get("engine", ""),
                        "kind": row.get("kind", "default"),
                        "ctx": row.get("ctx", ""),
                        "phase": row.get("phase", ""),
                        "tokenizer": str(row.get("checkpoint") or checkpoint),
                        **census_row(
                            row, row_tokenizer, prompt_root, cold_replies.get(key)
                        ),
                    }
                )
    return out


def markdown(rows: list[dict], model: str) -> str:
    groups = defaultdict(list)
    for row in rows:
        groups[
            (
                row["kind"],
                str(row["ctx"]),
                row["phase"],
                row["prompt_sha256"],
                row.get("tokenizer", model),
            )
        ].append(row)
    lines = [
        "# Stored decode reply census",
        "",
        f"Default tokenizer for records without checkpoint metadata: `{model}/tokenizer.json`; otherwise the record’s own local checkpoint tokenizer. All text-derived shares are **{approximate}**; reconstructed prompt files omit unretained request suffixes and chat templates. The CSV keeps every source file and line; unknowns are not zeros. Archived/failed/smoke runs are observations, not performance standings.",
        "",
        "| kind | ctx | phase | prompt sha (12) | tokenizer | replies | known | copied median (min–max) |",
        "|---|---:|---|---|---|---:|---:|---|",
    ]
    for (kind, ctx, phase, sha, tok), group in sorted(groups.items()):
        values = [r["copied"] for r in group if isinstance(r["copied"], (int, float))]
        share = (
            f"{statistics.median(values):.1%} ({min(values):.1%}–{max(values):.1%}); {approximate}"
            if values
            else unknown
        )
        lines.append(
            f"| {kind} | {ctx} | {phase} | {sha[:12] or unknown} | {Path(tok).name} | {len(group)} | {len(values)} | {share} |"
        )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt-root", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    rows = run(args.inputs, args.model, args.prompt_root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.with_suffix(".csv").open("w") as dest:
        writer = csv.DictWriter(
            dest, fieldnames=list(rows[0]) if rows else ["file", "copied"]
        )
        writer.writeheader()
        writer.writerows(rows)
    args.out.with_suffix(".md").write_text(markdown(rows, args.model))
    print(
        f"{len(rows)} decode replies; {sum(isinstance(r['copied'], (int, float)) for r in rows)} measured; {args.out.with_suffix('.csv')}"
    )


if __name__ == "__main__":
    main()
