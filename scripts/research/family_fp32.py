"""Does a prompt in fp32 (MLX's fast TF32 matmuls, weights quantized as they are) bring the first answer token closer to exact, on any model?

    family_fp32.py --model DIR --out DIR            exact float32 (written as the reference) and bf16
    family_fp32.py --model DIR --out DIR --tf32     bf16 again, fp32 activations with TF32, and the same with K/V stored in bf16; then times

80 tool prompts (``tool_prompts.py``), each with one checkpoint in its middle; the stock mlx-vlm model, int8 activations off."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "python"), str(Path(__file__).parent)]
os.environ["MLX_ENABLE_INT8_QMM"] = "0"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tf32", action="store_true")
    a = p.parse_args()
    import mlx.core as mx
    import numpy as np
    from kldcap import capture, teacher
    from mlx_vlm import load
    from mlx_vlm.models.cache import make_prompt_cache
    from tool_prompts import prompts
    from transformers import AutoTokenizer

    # the teacher module sets 0; MLX reads it at the first matmul
    os.environ["MLX_ENABLE_TF32"] = str(int(a.tf32))
    mx.set_cache_limit(4 << 30)
    x, y = mx.random.normal((512, 512)), mx.random.normal((512, 512))
    want = np.array(x).astype(np.float64) @ np.array(y)
    far = np.linalg.norm(np.array(x @ y) - want) / np.linalg.norm(want)
    if (far > 1e-5) != a.tf32:
        print(f"float32 matmul error {far:.1e} does not fit --tf32 {a.tf32}")
        return 1
    bf, fp = mx.bfloat16, mx.float32
    arch = capture.detect_arch(a.model, decode=True)
    tok = AutoTokenizer.from_pretrained(capture.tokenizer_dir(a.model))
    net, _ = load(a.model)
    lm = net.language_model
    name = Path(a.model).name
    a.out.mkdir(parents=True, exist_ok=True)

    def encode(p):
        messages = [{"role": "user", "content": p["question"]}]
        if arch == "qwen4":
            from yunshu_engine.arch.qwen4 import qwen4_chat

            text = qwen4_chat.render(
                messages,
                tools=p["tools"],
                add_generation_prompt=True,
                enable_thinking=False,
            )
        else:
            text = tok.apply_chat_template(
                messages,
                tools=p["tools"],
                add_generation_prompt=True,
                enable_thinking=False,
                tokenize=False,
            )
        return [int(t) for t in tok.encode(text, add_special_tokens=False)]

    suite = [(p["id"], encode(p)) for p in [*prompts()[:80:2], *prompts()[80::2]]]
    sizes = sorted(len(q) for _, q in suite)
    print(
        f"{name} ({arch}): {len(suite)} prompts of {sizes[0]} to {sizes[-1]} tokens",
        flush=True,
    )

    def each(cache, fn):
        def walk(v):
            if isinstance(v, mx.array):
                return fn(v)
            return type(v)(walk(i) for i in v) if isinstance(v, (list, tuple)) else v

        for c in cache:
            for k, v in list(vars(c).items()):
                if k != "offset":
                    setattr(c, k, walk(v))

    def to(dtype):
        return lambda v: v.astype(dtype) if mx.issubdtype(v.dtype, mx.floating) else v

    def prompt(q, cuts=(), stored=None):
        cache = make_prompt_cache(lm)
        edges = [0, *cuts, len(q)]
        for i, j in zip(edges, edges[1:], strict=False):
            got = lm(mx.array([q[i:j]]), cache=cache)
            lg = (got.logits if hasattr(got, "logits") else got)[:, -1].astype(fp)
            held: list = []
            each(cache, lambda v: held.append(v) or v)  # noqa: B023 - used in this round
            mx.eval(lg, held)
            if stored is not None:
                each(
                    [c for c in cache if hasattr(c, "keys")],
                    lambda v: to(fp)(to(stored)(v)),
                )
        return np.array(lg - mx.logsumexp(lg, axis=-1, keepdims=True))[0], cache

    keep = a.out / f"family-{name}-exact.npz"
    truth = dict(np.load(keep)) if a.tf32 else {}
    if a.tf32 and [len(q) for _, q in suite] != truth.pop("sizes").tolist():
        print("the reference was made from other prompts")
        return 1
    table, results = {}, {}

    def run(label, whole=False, stored=None):
        t0 = time.time()
        results[label] = {
            pid: prompt(q, () if whole else (len(q) // 128 * 64 or 64,), stored)[0]
            for pid, q in suite
        }
        print(f"{label}: {time.time() - t0:.0f} s", flush=True)

    def times(label):
        text = [t for _, q in suite for t in q]
        text = (text * (33000 // len(text) + 1))[:33000]
        for n in (1024, 8192, 32768):
            mx.clear_cache()
            mx.reset_peak_memory()
            held, best = mx.get_active_memory(), 1e9
            for _ in range(1 if n > 8192 else 3):
                t0 = time.perf_counter()
                _, cache = prompt(text[:n], tuple(range(2048, n, 2048)))
                best = min(best, time.perf_counter() - t0)
            peak = (mx.get_peak_memory() - held) / 1e9
            turn = 1e9
            for _ in range(3):
                t0 = time.perf_counter()
                got = lm(mx.array([text[n : n + 42]]), cache=cache)
                mx.eval((got.logits if hasattr(got, "logits") else got)[:, -1])
                turn = min(turn, time.perf_counter() - t0)
            print(
                f"{label}, {n} tokens: {best:.3f} s, 42 more {turn * 1e3:.0f} ms, peak over the model {peak:.1f} GB",
                flush=True,
            )

    run("bf16")
    if a.tf32:
        times("bf16")
    else:
        capture.upcast_attention([0])
        capture.exact_gdn(arch)
    teacher.widen(lm)
    seen: set = set()
    teacher.watch_layers(lm, seen)
    if a.tf32:
        run("fp32 activations, TF32")
        run("the same, K/V stored in bf16", stored=bf)
        times("fp32 activations, TF32")
    else:
        run("exact, whole", whole=True)
        run("exact, cut")
        truth = results.pop("exact, whole")
        np.savez(keep, sizes=np.array([len(q) for _, q in suite]), **truth)
    if seen != {"mlx.core.float32"}:
        print(f"layers returned {sorted(seen)}: not a float32 run")
        return 1
    for label, got in results.items():
        kl = {
            k: float((np.exp(truth[k]) * (truth[k] - v)).sum()) for k, v in got.items()
        }
        table[label] = kl
        v = list(kl.values())
        other = sum(int(truth[k].argmax() != got[k].argmax()) for k in got)
        print(
            f"{name} | {label:32} KL mean {np.mean(v):.4f} median {np.median(v):.5f} max {max(v):.2f} | another first token in {other} of {len(v)}",
            flush=True,
        )
    (a.out / f"family-{name}-{'tf32' if a.tf32 else 'fp32'}.json").write_text(
        json.dumps(table)
    )
    print(f"peak {mx.get_peak_memory() / 1e9:.1f} GB\nDONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
