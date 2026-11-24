"""Stock mlx-vlm greedy answers to the quality_needle items (no Yunshu kernel imported): does the model itself miss them at this context?

    stock_needle.py MODEL [--facts 2300] [--items 4]
Same prompts as python/yunshu_verify/executors/needle.py (thinking off), prefill in 2048-row chunks; prints one JSON line per item and exits 0 only if all are correct.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))


def prompt_for(body: str, shelf: int, nonce: str = "stock") -> str:
    return f"[session {nonce}] {body}\nQuestion: which ledger volume is on shelf {shelf}? Answer with just the number."


def correct(shelf: int, reply: str) -> bool:
    return str(shelf * 7 + 3) in reply


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--facts", type=int, default=2300)
    ap.add_argument("--items", type=int, default=4)
    ap.add_argument(
        "--nonces",
        default="stock",
        help="comma list: every shelf is asked once per nonce",
    )
    a = ap.parse_args(argv)
    import mlx.core as mx
    import numpy as np
    from mlx_vlm import load
    from mlx_vlm.models import cache as vcache

    from yunshu_verify.executors.identity import facts
    from yunshu_verify.executors.needle import shelves

    model, proc = load(a.model)
    tok = getattr(proc, "tokenizer", proc)
    lm = model.language_model
    eos = {
        i
        for i in (tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>"))
        if isinstance(i, int)
    }
    body = facts(a.facts)
    ok_all = True
    for nonce, s in [
        (nn, sh) for nn in a.nonces.split(",") for sh in shelves(a.facts, a.items)
    ]:
        ids = tok.apply_chat_template(
            [{"role": "user", "content": prompt_for(body, s, nonce)}],
            add_generation_prompt=True,
            tokenize=True,
            enable_thinking=False,
        )
        ids = [int(i) for i in (ids["input_ids"] if hasattr(ids, "keys") else ids)]
        cache = vcache.make_prompt_cache(lm)
        x = np.asarray(ids)[None]
        lg = None
        for c in range(0, x.shape[1], 2048):
            lg = lm(mx.array(x[:, c : c + 2048]), cache=cache).logits[:, -1]
            mx.eval(lg)
        out: list[int] = []
        for _ in range(24):
            t = int(mx.argmax(lg, axis=-1).item())
            if t in eos:
                break
            out.append(t)
            lg = lm(mx.array([[t]]), cache=cache).logits[:, -1]
            mx.eval(lg)
        reply = tok.decode(out)
        ok = correct(s, reply)
        ok_all = ok_all and ok
        print(
            json.dumps(
                {
                    "nonce": nonce,
                    "shelf": s,
                    "prompt_tokens": len(ids),
                    "ok": ok,
                    "reply": reply,
                }
            ),
            flush=True,
        )
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
