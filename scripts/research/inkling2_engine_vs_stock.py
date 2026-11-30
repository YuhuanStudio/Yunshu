"""Greedy tokens of stock mlx-vlm against the Yunshu engine on one checkpoint (same rendered prompt), per prompt length.

    python scripts/research/inkling2_engine_vs_stock.py --model DIR [--sizes 20,300,3000] [--max-tokens 32]

Stock arm: mlx_vlm.load + stream_generate (greedy). Engine arm: Engine.generate_stream with the same messages (the engine renders the same
template; thinking default). Prints the first diverging step per length; exit 1 when any length differs. A prompt longer than the checkpoint's
sliding window (tiny: 64, real: 1024) rolls the windowed caches; one longer than the prefill step crosses a chunk boundary."""

from __future__ import annotations

import argparse
import asyncio
import os
import sys


def user_text(n_words: int) -> str:
    base = "The quick brown fox jumps over the lazy dog near the river bank. "
    return (base * (n_words // 13 + 1))[
        : n_words * 5
    ] + "\nWhat is 2+3? Answer briefly."


def stock_tokens(path: str, texts: list[str], max_tokens: int) -> list[list[int]]:
    import mlx.core as mx
    from mlx_vlm import load, stream_generate

    model, processor = load(path)
    tok = getattr(processor, "tokenizer", processor)
    out = []
    for t in texts:
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": t}], tokenize=False, add_generation_prompt=True
        )
        print(
            "  STOCK-IDS",
            processor(text=[prompt], return_tensors="np")["input_ids"][0].tolist(),
            flush=True,
        )
        print("  STOCK-PROMPT", repr(prompt[-160:]), flush=True)
        ids = []
        for r in stream_generate(
            model, processor, prompt, max_tokens=max_tokens, temperature=0.0
        ):
            if len(ids) < 3:
                lp = r.logprobs
                top = mx.argsort(lp)[-3:][::-1].tolist()
                print(
                    "  STOCK-TOP",
                    len(ids),
                    [(i, round(float(lp[i]), 3)) for i in top],
                    flush=True,
                )
            ids.append(int(r.token) if getattr(r, "token", None) is not None else -1)
        out.append(ids)
        mx.clear_cache()
    return out


async def engine_tokens(
    path: str, texts: list[str], max_tokens: int
) -> list[list[int]]:
    from yunshu_engine import settings
    from yunshu_engine.engine import Engine
    from yunshu_engine.types import EngineConfig

    settings.set_override("YUNSHU_APC_DISK", False)
    eng = Engine(path, EngineConfig(prefill_step_size=2048))
    await eng.start()
    out = []
    for t in texts:
        print(
            "  ENGINE-IDS",
            eng._peek_prompt_ids([{"role": "user", "content": t}], None, None),
            flush=True,
        )
        print(
            "  ENGINE-PROMPT",
            repr(
                eng._apply_vlm_template_with_cache([{"role": "user", "content": t}])[
                    -160:
                ]
            ),
            flush=True,
        )
        ids: list[int] = []
        async for o in eng.generate_stream(
            messages=[{"role": "user", "content": t}],
            max_tokens=max_tokens,
            temperature=0,
            logprobs=True,
            top_logprobs=3,
        ):
            ids += [e["token_id"] for e in (o.logprobs or [])]
            if o.prompt_tokens and not ids[1:]:
                print("  ENGINE-PROMPT-TOKENS", o.prompt_tokens, flush=True)
            if len(ids) <= 3:
                print(
                    "  ENGINE-TOP",
                    len(ids),
                    [
                        [
                            (x["token_id"], round(x["logprob"], 3))
                            for x in e["top_logprobs"]
                        ]
                        for e in (o.logprobs or [])
                    ],
                    flush=True,
                )
        out.append(ids)
    from yunshu_engine import engagement

    print("  ENGAGED", {k: v for k, v in engagement.snapshot().items()}, flush=True)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--sizes", default="20,300,3000")
    ap.add_argument("--max-tokens", type=int, default=32)
    a = ap.parse_args(argv)
    a.model = os.path.expandvars(a.model)
    sizes = [int(x) for x in a.sizes.split(",")]
    texts = [user_text(n) for n in sizes]
    stock = stock_tokens(a.model, texts, a.max_tokens)
    eng = asyncio.run(engine_tokens(a.model, texts, a.max_tokens))
    bad = 0
    for n, s, e in zip(sizes, stock, eng, strict=True):
        # the engine reports no event for the reasoning-open token (a state switch), stock lists it
        s, e = [x for x in s if x != 200008], [x for x in e if x != 200008]
        k = next(
            (i for i, (x, y) in enumerate(zip(s, e, strict=False)) if x != y), None
        )
        if k is None and len(s) != len(e):
            k = min(len(s), len(e))
        print(
            f"words {n}: stock {len(s)} tokens, engine {len(e)} tokens, first difference at {k}"
        )
        if k is not None:
            bad += 1
            print("  stock ", s[:12], "\n  engine", e[:12])
    print("ENGINE-VS-STOCK", "DIFFER" if bad else "EQUAL")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
