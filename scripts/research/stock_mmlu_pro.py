"""Stock mlx-vlm greedy accuracy on the quality_mmlu_pro items (thinking off, no Yunshu kernel imported).

    stock_mmlu_pro.py MODEL [--items 100]
Same items, prompt and letter extraction as python/yunshu_verify/executors/quality_eval.py. Prints one JSON line per item and a
final summary line {"accuracy": ..., "n": ...}; exits 0 (the number is the evidence, not a verdict).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from collections.abc import Callable

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from yunshu_verify import paths as host  # noqa: E402  (machine paths: one source)
from yunshu_verify.executors import quality_eval as qe  # noqa: E402

DATASET = {
    "name": "mmlu_pro",
    "paths": [
        str(host.DATASETS / "mmlu_pro/mmlu_pro_test.jsonl"),
        "reference/omlx/omlx/eval/data/mmlu_pro_test.jsonl",
    ],
}


def run_items(
    generate: Callable[[str], str], items: list[dict]
) -> tuple[list[dict], float]:
    """Score ``generate(prompt) -> reply`` on ``items`` with the executor's own prompt and extraction."""
    rows = []
    for item in items:
        ok, pred = qe.score_letter(generate(qe.prompt_letter(item)), item)
        rows.append(
            {"id": item["id"], "answer": item["answer"], "pred": pred, "ok": ok}
        )
    return rows, (sum(r["ok"] for r in rows) / len(rows) if rows else 0.0)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--items", type=int, default=100)
    a = ap.parse_args(argv)
    from mlx_vlm import generate, load

    model, proc = load(a.model)
    tok = getattr(proc, "tokenizer", proc)

    def gen(prompt: str) -> str:
        text = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=False,
        )
        out = generate(model, proc, text, max_tokens=64, temperature=0.0, verbose=False)
        return str(getattr(out, "text", out))

    rows, acc = run_items(gen, qe._mmlu_items({**DATASET, "items": a.items}))
    for r in rows:
        print(json.dumps(r), flush=True)
    print(json.dumps({"accuracy": round(acc, 3), "n": len(rows)}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
