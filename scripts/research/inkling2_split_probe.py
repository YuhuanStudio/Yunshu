"""Is the Inkling forward split-invariant? Last-position logits of one prompt, whole against split, in one process (stock classes only).

    python scripts/research/inkling2_split_probe.py --model DIR

A: the whole prompt in one forward. B: everything but the last token, then the last token alone (how the engine's generic layer and
the stock generator end a prompt). C: ten-token chunks then the last token. Prints the top-3 logprobs of each and the largest absolute
difference over the vocabulary. Exit 1 when A and B differ by more than 0.25 in any logprob of A's top 20."""

from __future__ import annotations

import argparse
import os
import sys


def logprobs(model, ids, splits):
    import mlx.core as mx

    lm = model.language_model
    cache = model.make_cache()
    pos = 0
    out = None
    for end in [*splits, len(ids)]:
        x = mx.array(ids[pos:end])[None]
        out = lm(x, cache=cache)
        logits = getattr(out, "logits", out)
        mx.eval(logits)
        pos = end
    last = logits[0, -1].astype(mx.float32)
    return last - mx.logsumexp(last)


def main(argv=None) -> int:
    import mlx.core as mx
    from mlx_vlm import load

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--words", type=int, default=20)
    a = ap.parse_args(argv)
    model, processor = load(os.path.expandvars(a.model))
    tok = getattr(processor, "tokenizer", processor)
    text = "The quick brown fox jumps over the lazy dog. " * a.words + "What is 2+3?"
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True
    )
    ids = tok.encode(prompt, add_special_tokens=False)
    print("prompt tokens", len(ids), flush=True)
    n = len(ids)
    runs = {
        "A whole": [],
        "B n-1 + 1": [n - 1],
        "C chunks of 10 + 1": [*range(10, n - 1, 10), n - 1],
    }
    res = {}
    for name, splits in runs.items():
        lp = logprobs(model, ids, splits)
        top = mx.argsort(lp)[-3:][::-1].tolist()
        print(name, [(i, round(float(lp[i]), 3)) for i in top], flush=True)
        res[name] = lp
    base = res["A whole"]
    top20 = mx.argsort(base)[-20:]
    bad = 0
    for name, lp in res.items():
        d = float(mx.abs(lp[top20] - base[top20]).max())
        print(f"{name}: max |logprob - A| over A's top 20 = {d:.4f}")
        bad += d > 0.25
    print("SPLIT", "VARIANT" if bad else "INVARIANT")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
