"""Stock mlx-vlm reference for the long_ladder recall question (no Yunshu kernel is imported).

Builds the same ledger prompt as the long_ladder cell, runs mlx-vlm's own language model with a chunked prefill and a greedy
decode, and reports whether the first line of the reply is the expected ledger volume. Usage:
    stock_long_recall.py MODEL RUNG [RUNG ...] [--decode 24] [--step 2048]
Exit code 1 if any rung is wrong (the verdict is the finding; the caller reads the printed JSON lines).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time


def question(shelf: int) -> str:
    return (
        f"\nQuestion: which ledger volume is on shelf {shelf}? Reply with the number alone on the first line, "
        "then count from 1 to 80, one number per line."
    )


def build_prompt(n: int, nonce: str = "stock") -> tuple[str, int]:
    from yunshu_verify.executors.identity import facts

    shelf = max(1, 2 * n // 3)
    return f"[session {nonce}] " + facts(n) + question(shelf), shelf


def expected_volume(shelf: int) -> int:
    return shelf * 7 + 3


def first_line_number(reply: str) -> int | None:
    line = reply.strip().split("\n", 1)[0].strip()
    return int(line) if line.isdigit() else None


def size_to_budget(
    count_tokens, budget: int, passes: int = 8, nonce: str = "stock"
) -> tuple[str, int, int]:
    """(prompt, tokens, shelf): scale the fact count until the templated prompt fills 97-100% of the budget."""
    n = max(50, budget // 16)
    prompt, shelf, count = "", 1, 0
    for _ in range(passes):
        prompt, shelf = build_prompt(n, nonce)
        count = count_tokens(prompt)
        if budget * 0.97 <= count <= budget:
            break
        n = max(50, int(n * budget / max(count, 1)))
    return prompt, count, shelf


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("rungs", type=int, nargs="+")
    ap.add_argument("--decode", type=int, default=24)
    ap.add_argument("--step", type=int, default=2048)
    ap.add_argument(
        "--nonces",
        default="stock",
        help="comma list: one prompt per nonce at every rung",
    )
    ap.add_argument(
        "--facts", type=int, default=0, help="fixed fact count (skips the sizing pass)"
    )
    return ap


def main(argv: list[str]) -> int:
    a = parser().parse_args(argv)
    import mlx.core as mx
    import numpy as np
    from mlx_vlm import load
    from mlx_vlm.models import cache as vcache

    model, proc = load(a.model)
    tok = getattr(proc, "tokenizer", proc)
    lm = model.language_model

    def templ(prompt: str) -> list[int]:
        ids = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            tokenize=True,
            enable_thinking=False,
        )
        return [int(i) for i in (ids["input_ids"] if hasattr(ids, "keys") else ids)]

    eos = {
        i
        for i in (tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>"))
        if isinstance(i, int)
    }
    bad = 0
    for rung, nonce in [(r, nn) for r in a.rungs for nn in a.nonces.split(",")]:
        budget = rung - 64 - 64  # the cell's prompt_budget(rung, decode=64)
        if a.facts:
            prompt, shelf = build_prompt(a.facts, nonce)
            count = len(templ(prompt))
        else:
            prompt, count, shelf = size_to_budget(
                lambda p: len(templ(p)), budget, nonce=nonce
            )
        ids = templ(prompt)
        cache = vcache.make_prompt_cache(lm)
        x = np.asarray(ids)[None]
        t0 = time.perf_counter()
        lg = None
        for c in range(0, x.shape[1], a.step):
            lg = lm(mx.array(x[:, c : c + a.step]), cache=cache).logits[:, -1]
            mx.eval(lg)
        ttft = time.perf_counter() - t0
        out: list[int] = []
        for _ in range(a.decode):
            t = int(mx.argmax(lg, axis=-1).item())
            if t in eos:
                break
            out.append(t)
            lg = lm(mx.array([[t]]), cache=cache).logits[:, -1]
            mx.eval(lg)
        reply = tok.decode(out)
        got, want = first_line_number(reply), expected_volume(shelf)
        bad += got != want
        print(
            json.dumps(
                {
                    "rung": rung,
                    "nonce": nonce,
                    "prompt_sha": hashlib.sha1(prompt.encode()).hexdigest()[:10],
                    "prompt_tokens": len(ids),
                    "shelf": shelf,
                    "expected": want,
                    "got": got,
                    "ok": got == want,
                    "prefill_s": round(ttft, 1),
                    "reply": reply[:60],
                }
            ),
            flush=True,
        )
        del cache
        mx.clear_cache()
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
