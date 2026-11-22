"""Hot-set policy A/B on a real checkpoint: the plain policy (equal slots, empty start, LRU) against the profile policy
(profile seed + per-layer slots + LRU), same prompts, hit rate and decode speed.

  estream_policy_ab.py MODEL OUT.json --fraction 0.5 --profile PROFILE.npz|none [--tokens 200]

``--profile none``: the plain policy. A profile is the counts of ``estream_trace_decode.py`` traces
(``expert_policy.profile_from_trace``) written with ``--make-profile TRACE.npz PROFILE.npz`` (CPU only, no model).
The test prompts are NOT the ones the trace was recorded on (a profile that only works on its own prompts is not a profile).
Output: per prompt the decode tokens, seconds, tok/s and the hit rate of that prompt (the first is cold).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

TEST_PROMPTS = {
    "qa": "Explain, step by step, how a transformer language model produces its next token, and why attention helps.",
    "sum": "Summarize the causes and consequences of the 2008 financial crisis in five detailed paragraphs.",
    "zh": "請用繁體中文說明量子電腦與傳統電腦的差異，並舉出三個可能的應用情境與各自的限制。",
    "tools": (
        "You are an agent with the tools list_dir(path), grep(pattern) and edit_file(path, patch). The user asks: rename the "
        'function foo to bar everywhere. Reply with a JSON list of tool calls only, like {"tool": "...", "arguments": {...}}.'
    ),
    "code": "Write a Rust program that parses a CSV file of orders and prints the total per customer, with error handling.",
}


def make_profile(trace: str, out: str) -> int:
    import numpy as np  # noqa: F401

    from yunshu_engine import expert_policy

    counts = expert_policy.profile_from_trace(trace)
    expert_policy._write(Path(out), counts, f"trace {trace}")
    print(f"wrote {out}: {len(counts)} layers", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--fraction", type=float, default=0.5)
    ap.add_argument("--profile", default="none")
    ap.add_argument("--tokens", type=int, default=200)
    ap.add_argument("--make-profile", nargs=2, metavar=("TRACE", "PROFILE"))
    a = ap.parse_args()
    if a.make_profile:
        return make_profile(*a.make_profile)
    if not a.model or not a.out:
        ap.error("MODEL and OUT are required")

    import mlx.core as mx
    from mlx_vlm import load
    from mlx_vlm.generate import stream_generate

    from yunshu_engine import expert_policy
    from yunshu_engine import expert_stream as es

    profile = None if a.profile == "none" else expert_policy._read(Path(a.profile))
    if a.profile != "none" and not profile:
        print(f"empty or unreadable profile {a.profile}", file=sys.stderr)
        return 1
    model, processor = load(a.model, lazy=True)
    arenas = es.attach(model, a.model, a.fraction, profile=profile)
    mx.eval(model.parameters())
    tok = getattr(processor, "tokenizer", processor)
    rows = []
    prev = es.stats(arenas)
    for name, text in TEST_PROMPTS.items():
        if getattr(tok, "chat_template", None):
            text = tok.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=False,
                add_generation_prompt=True,
            )
        t0 = time.perf_counter()
        n = 0
        for _ in stream_generate(
            model, processor, text, max_tokens=a.tokens, temperature=0.0
        ):
            n += 1
        dt = time.perf_counter() - t0
        cur = es.stats(arenas)
        dh, dm = cur["hits"] - prev["hits"], cur["misses"] - prev["misses"]
        rows.append(
            dict(
                prompt=name,
                tokens=n,
                seconds=round(dt, 2),
                tok_s=round(n / dt, 2),
                hit_rate=round(dh / (dh + dm), 4) if dh + dm else None,
                hits=dh,
                misses=dm,
            )
        )
        print(rows[-1], flush=True)
        prev = cur
    total = es.stats(arenas)
    out = dict(
        model=a.model,
        fraction=a.fraction,
        profile=a.profile,
        rows=rows,
        hit_rate=total["hit_rate"],
        bytes_read=total["bytes_read"],
        slots=sum(x.slots for x in arenas),
    )
    Path(a.out).write_text(json.dumps(out, indent=1))
    print("wrote", a.out, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
