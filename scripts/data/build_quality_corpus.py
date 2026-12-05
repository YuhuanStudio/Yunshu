"""Build scripts/data/quality_corpus.jsonl: the fixed corpus of ``yunshu-verify quality``.

50 windows of 512 tokens plus 6 of 17000 (long context), cut at a token boundary of the given tokenizer: 13 English prose (repo docs), 13 code (repo python),
12 math (GSM8K test questions with worked solutions, public dataset), 12 Chinese (repo zh docs). Deterministic: sorted sources, seeded shuffle.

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
TOKENS = 512
PLAN = (("prose", 13), ("code", 13), ("math", 12), ("zh", 12))
LONG = (("prose", 3), ("code", 3))  # 6 windows of LONG_TOKENS: long context, past the 16K keys where the decode attention kernel changes
LONG_TOKENS = 17000
SEED = 20261205


def sources(group: str, gsm8k: Path) -> list[str]:
    if group == "prose":
        files = sorted(ROOT.glob("docs/*.md")) + sorted(ROOT.glob("docs/guides/*.md"))
    elif group == "code":
        files = sorted(ROOT.glob("python/yunshu_engine/**/*.py"))
    elif group == "zh":
        files = sorted(ROOT.glob("frontend/docs/**/*.zh-*.mdx")) + sorted(ROOT.glob("README.zh-*.md"))
    else:
        rows = [json.loads(x) for x in gsm8k.read_text().splitlines() if x.strip()]
        random.Random(SEED).shuffle(rows)
        return [f"Question: {r['question']}\nSolution: {r['answer']}\n\n" for r in rows[:400]]
    texts = [f.read_text(errors="ignore") for f in files if f.is_file() and f.stat().st_size > 2000]
    random.Random(SEED).shuffle(texts)
    return texts


def main(argv: list[str]) -> int:
    from transformers import AutoTokenizer

    model = argv[0]
    gsm8k = Path(argv[argv.index("--gsm8k") + 1]) if "--gsm8k" in argv else Path("/Volumes/P5Plus/datasets/gsm8k/gsm8k_test.jsonl")
    tok = AutoTokenizer.from_pretrained(model)
    rows = []
    for group, count in PLAN:
        pool = sources(group, gsm8k)
        cursor = 0
        for i in range(count):
            text = ""
            while len(tok.encode(text)) < TOKENS + 8:  # a window is the middle of a source (skip license headers)
                text += pool[cursor % len(pool)]
                cursor += 1
            ids = tok.encode(text)
            skip = min(len(ids) - TOKENS, 64) if group in ("prose", "code") else 0
            window = tok.decode(ids[skip : skip + TOKENS])
            rows.append({"id": f"{group}-{i}", "group": group, "tokens": len(tok.encode(window)), "text": window})
    for group, count in LONG:
        pool = sources(group, gsm8k)
        cursor = 0
        for i in range(count):
            text = ""
            while len(tok.encode(text)) < LONG_TOKENS + 8:
                text += pool[(cursor + 7) % len(pool)]  # other sources than the short windows' first ones
                cursor += 1
            ids = tok.encode(text)
            window = tok.decode(ids[:LONG_TOKENS])
            rows.append({"id": f"long-{group}-{i}", "group": "long", "tokens": len(tok.encode(window)), "text": window})
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    h = hashlib.sha256(OUT.read_bytes()).hexdigest()
    print(json.dumps({"windows": len(rows), "tokens": sum(r["tokens"] for r in rows), "sha256": h}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
