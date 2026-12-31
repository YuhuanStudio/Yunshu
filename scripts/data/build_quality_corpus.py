"""Build scripts/data/quality_corpus.jsonl: the fixed corpus of ``yunshu-verify quality``.

28 windows of 2048 tokens (7 English prose from the repo docs, 7 code from the repo python, 7 math from GSM8K test questions with worked
solutions, 7 Chinese from the repo zh docs) and two long windows (17,000 and 65,000 tokens: past the 16K keys where the decode attention kernel
changes, and the longest the gate scores), cut at a token boundary of the given tokenizer. Deterministic: sorted sources, seeded shuffle.

    python scripts/data/build_quality_corpus.py <model-dir-with-tokenizer> [--gsm8k PATH]
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).with_name("quality_corpus.jsonl")
TOKENS = 2048
DOMAINS = ("prose", "code", "math", "zh")
PER_DOMAIN = 7
LONG = (("prose", 17000), ("code", 65000))  # (source, tokens)
SEED = 20261205


def sources(group: str, gsm8k: Path) -> list[str]:
    if group == "prose":
        files = sorted(ROOT.glob("docs/*.md")) + sorted(ROOT.glob("docs/guides/*.md"))
        manifest = ROOT / "docs/doc_sources.json"
        canonical = json.loads(manifest.read_text()) if manifest.exists() else {}
        files = sorted(
            {
                ROOT / canonical.get(str(p.relative_to(ROOT)), str(p.relative_to(ROOT)))
                for p in files
            }
        )
    elif group == "code":
        files = sorted(ROOT.glob("python/yunshu_engine/**/*.py"))
    elif group == "zh":
        files = sorted(ROOT.glob("frontend/docs/**/*.zh-*.mdx")) + sorted(
            ROOT.glob("README.zh-*.md")
        )
    else:
        rows = [json.loads(x) for x in gsm8k.read_text().splitlines() if x.strip()]
        random.Random(SEED).shuffle(rows)
        return [
            f"Question: {r['question']}\nSolution: {r['answer']}\n\n"
            for r in rows[:600]
        ]
    texts = [
        f.read_text(errors="ignore")
        for f in files
        if f.is_file() and f.stat().st_size > 2000
    ]
    random.Random(SEED).shuffle(texts)
    return texts


def take(
    tok, pool: list[str], cursor: int, tokens: int, skip_header: bool
) -> tuple[str, int]:
    """Consecutive sources from ``cursor`` until ``tokens`` tokens (a window is the middle of a source for prose and code: license headers are skipped)."""
    text = ""
    while len(tok.encode(text)) < tokens + 80:
        text += pool[cursor % len(pool)]
        cursor += 1
    ids = tok.encode(text)
    skip = min(len(ids) - tokens, 64) if skip_header else 0
    return tok.decode(ids[skip : skip + tokens]), cursor


def main(argv: list[str]) -> int:
    from transformers import AutoTokenizer

    gsm8k = (
        Path(argv[argv.index("--gsm8k") + 1])
        if "--gsm8k" in argv
        else Path("/Volumes/P5Plus/datasets/gsm8k/gsm8k_test.jsonl")
    )
    tok = AutoTokenizer.from_pretrained(argv[0])
    pools = {g: sources(g, gsm8k) for g in DOMAINS}
    cursors = dict.fromkeys(DOMAINS, 0)
    rows = []
    for i in range(PER_DOMAIN):
        for group in DOMAINS:
            text, cursors[group] = take(
                tok, pools[group], cursors[group], TOKENS, group in ("prose", "code")
            )
            rows.append(
                {
                    "id": f"{group}-{i}",
                    "group": group,
                    "tokens": len(tok.encode(text)),
                    "text": text,
                }
            )
    for i, (group, tokens) in enumerate(LONG):
        # other sources than the short windows' (the cursor continues where the short ones stopped)
        text, cursors[group] = take(tok, pools[group], cursors[group] + 3, tokens, True)
        rows.append(
            {
                "id": f"long-{i}",
                "group": "long",
                "tokens": len(tok.encode(text)),
                "text": text,
            }
        )
    OUT.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )
    h = hashlib.sha256(OUT.read_bytes()).hexdigest()
    print(
        json.dumps(
            {
                "windows": len(rows),
                "tokens": sum(r["tokens"] for r in rows),
                "sha256": h,
            }
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
