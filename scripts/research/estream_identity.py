"""Greedy decode of a MoE checkpoint, resident or with streamed experts; writes tokens, a hash of every step's
full log-prob vector, and tok/s. Two runs (resident / streamed) are compared with --compare.

  estream_identity.py MODEL --out R.json [--fraction 0.5] [--tokens 128] [--prompt prose|code]
  estream_identity.py --compare R.json S.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time

PROMPTS = {
    "prose": "Write a long, detailed essay about the history of the printing press and how it changed European society.",
    "code": "Write a complete Python module implementing an LRU cache with TTL expiry, thread safety and pytest tests.",
}


def compare(a: str, b: str) -> int:
    ra, rb = json.load(open(a)), json.load(open(b))
    bad = [i for i, (x, y) in enumerate(zip(ra["steps"], rb["steps"])) if x != y]
    print(
        f"steps {len(ra['steps'])} vs {len(rb['steps'])}; first mismatch {bad[:1]}; mismatches {len(bad)}"
    )
    print(f"tok/s {ra['tps']:.2f} vs {rb['tps']:.2f}; {rb.get('stats')}")
    ok = len(ra["steps"]) == len(rb["steps"]) and not bad
    print("IDENTICAL" if ok else "MISMATCH")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?")
    ap.add_argument("--out")
    ap.add_argument("--fraction", type=float, default=0.0)
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--prompt", default="prose")
    ap.add_argument(
        "--prompt-tokens",
        type=int,
        default=0,
        help="a prompt of about this many tokens (text repeated)",
    )
    ap.add_argument("--compare", nargs=2)
    a = ap.parse_args()
    if a.compare:
        return compare(*a.compare)
    import mlx.core as mx
    import numpy as np
    from mlx_vlm import load
    from mlx_vlm.generate import stream_generate

    from yunshu_engine import expert_stream as es

    t0 = time.time()
    model, processor = load(a.model, lazy=bool(a.fraction))
    arenas = es.attach(model, a.model, a.fraction) if a.fraction else None
    mx.eval(model.parameters())
    print(
        f"loaded {time.time() - t0:.0f}s, mem {mx.get_active_memory() / 2**30:.1f} GiB",
        flush=True,
    )
    tok = getattr(processor, "tokenizer", processor)
    text = PROMPTS[a.prompt]
    if a.prompt_tokens:
        base = open(
            __file__
        ).read()  # real text: this script's own source, repeated and cut to N tokens
        ids = tok.encode(
            "Summarize the following notes.\n" + base * 40, add_special_tokens=False
        )[: a.prompt_tokens]
        text = tok.decode(ids)
    if getattr(tok, "chat_template", None):
        text = tok.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False,
            add_generation_prompt=True,
        )
    steps, t_first, t_last, n = [], None, None, 0
    t_gen, stats_first = time.time(), None
    for r in stream_generate(
        model, processor, text, max_tokens=a.tokens, temperature=0.0
    ):
        now = time.time()
        if t_first is None:
            t_first = now
            stats_first = es.stats(arenas) if arenas else None
        t_last = now
        lp = (
            np.asarray(r.logprobs.astype(mx.float32)) if r.logprobs is not None else b""
        )
        steps.append([int(r.token), hashlib.sha256(lp.tobytes()).hexdigest()[:16]])
        n += 1
    tps = (n - 1) / (t_last - t_first) if n > 1 else 0.0
    res = dict(
        model=a.model,
        fraction=a.fraction,
        tokens=n,
        tps=tps,
        steps=steps,
        peak_gib=mx.get_peak_memory() / 2**30,
        stats=es.stats(arenas) if arenas else None,
        ttft=t_first - t_gen,
        prefill_stats=stats_first,
        prompt_tokens=a.prompt_tokens,
    )
    if arenas:
        st, d = res["stats"], max(1, n - 1)
        lookups = (st["hits"] + st["misses"]) - (
            stats_first["hits"] + stats_first["misses"]
        )
        res["decode"] = dict(
            bytes_per_token=(st["bytes_read"] - stats_first["bytes_read"]) / d,
            hit_rate=(st["hits"] - stats_first["hits"]) / max(1, lookups),
            time_ms_per_token={
                k: 1000 * (st["time_s"][k] - stats_first["time_s"][k]) / d
                for k in st["time_s"]
            },
        )
    json.dump(res, open(a.out, "w"))
    print(
        f"complete ttft={res['ttft']:.1f}s decode={res.get('decode')} tps={tps:.2f} peak={res['peak_gib']:.1f} GiB stats={res['stats']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
