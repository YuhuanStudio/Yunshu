"""Paired decode speed and greedy identity of Inkling-2-Mini: stock classes against the owned fused modules, same process, interleaved.

    inkling2_decode_bench.py --model DIR [--steps 48] [--reps 3] [--modules attention,residual,moe]       (gpuq only)

For each prompt (about 512 tokens, three different texts): a fresh prefill and `steps` greedy T=1 decode steps with the stock modules, then
the same with the listed arch/inkling2 installs applied, `reps` times alternating, median step time per arm. Prints tokens equal / DIFFER per
prompt (greedy ids of the stock arm against the owned arm) and the top-1 log-probability difference at the first decode step."""

from __future__ import annotations

import argparse
import importlib
import os
import statistics
import sys
import time

TEXTS = (
    "The quick brown fox jumps over the lazy dog. " * 40 + "What is 2+3?",
    "def fibonacci(n):\n    return n if n < 2 else fibonacci(n - 1) + fibonacci(n - 2)\n"
    * 25
    + "Explain this code.",
    "Rayleigh scattering makes the sky blue because shorter wavelengths scatter more strongly. "
    * 20
    + "Summarize.",
)


def main() -> int:
    import mlx.core as mx
    from mlx_vlm import load

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--steps", type=int, default=48)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--modules", default="attention,residual,moe")
    a = ap.parse_args()
    model, processor = load(os.path.expandvars(a.model))
    tok = getattr(processor, "tokenizer", processor)
    lm = model.language_model
    from mlx_vlm.models.inkling2 import language as L

    captured: list = []
    route = L._route

    def route_capture(*args, **kw):
        out = route(*args, **kw)
        captured.append(out[0])
        return out

    L._route = route_capture
    from yunshu_engine.arch.inkling2 import moe_decode as moe_decode_block

    moe_decode_block.CAPTURE = captured

    def run(text):
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False,
            add_generation_prompt=True,
        )
        ids = tok.encode(prompt, add_special_tokens=False)[:512]
        cache = model.make_cache()
        out = lm(mx.array(ids)[None], cache=cache)
        logits = getattr(out, "logits", out)[:, -1]
        token = mx.argmax(logits, axis=-1)
        mx.eval(token)
        from yunshu_engine import engagement as eg

        def cnt(k):
            return eg.snapshot().get(k, {}).get("count", 0)

        times, tokens, first, gaps, experts, logps = [], [], None, [], [], []
        g0, u0 = cnt("inkling2_sink_mask"), cnt("inkling2_fused_projections")
        for i in range(a.steps + 8):
            t0 = time.perf_counter()
            out = lm(token[:, None], cache=cache)
            step_logits = getattr(out, "logits", out)[:, -1]
            token = mx.argmax(step_logits, axis=-1)
            mx.eval(token)
            dt = time.perf_counter() - t0
            experts.append([sorted(c.reshape(-1).tolist()) for c in captured])
            captured.clear()
            lp32 = step_logits.astype(mx.float32)
            logps.append(lp32 - mx.logsumexp(lp32, axis=-1, keepdims=True))
            top2 = mx.topk(step_logits.astype(mx.float32), 2, axis=-1)
            gaps.append(float((top2[..., 1] - top2[..., 0]).abs().item()))
            if i == 0:
                lp = step_logits.astype(mx.float32)
                first = float((lp - mx.logsumexp(lp)).max())
            if i >= 8:
                times.append(dt)
            tokens.append(int(token.item()))
        mx.eval(logps)
        dg, du = (
            cnt("inkling2_sink_mask") - g0,
            cnt("inkling2_fused_projections") - u0,
        )
        if dg or du:
            print(
                f"DECODE per step: sink-mask attention calls {dg / len(tokens):.1f}, fused-projection calls {du / len(tokens):.1f}",
                flush=True,
            )
        return statistics.median(times), tokens, first, gaps, experts, logps

    results = {}
    stock = {t: run(t) for t in TEXTS}  # warm the stock arm and keep its tokens
    swapped = {}
    for name in a.modules.split(","):
        swapped[name] = importlib.import_module(
            f"yunshu_engine.arch.inkling2.{name}"
        ).install(model)
    print("OWNED", swapped, flush=True)
    owned = {t: run(t) for t in TEXTS}
    from yunshu_engine import engagement

    print(
        "ENGAGED",
        {k: v["count"] for k, v in engagement.snapshot().items() if "inkling2" in k},
        flush=True,
    )
    snap = engagement.snapshot()
    gate = snap.get("inkling2_sink_mask", {}).get("count", 0)
    up = snap.get("inkling2_fused_projections", {}).get("count", 0)
    print(
        f"ENGAGED sink-mask {gate}, fused projections {up}",
        flush=True,
    )
    for _, m in model.named_modules():
        if type(m).__name__ == "MessageController":
            print(
                "CONTROLLER dtypes",
                m.down_weight.dtype,
                m.forget_weight.dtype,
                m.gain_weight.dtype,
                flush=True,
            )
            break
    for rep in range(a.reps):
        for t in TEXTS:
            results.setdefault(t, {"stock": [], "owned": []})
            results[t]["owned"].append(run(t)[0])
    from yunshu_engine.blocks import owned as owned_mod

    owned_mod.release_all()
    for rep in range(a.reps):
        for t in TEXTS:
            results[t]["stock"].append(run(t)[0])
    bad = 0
    for n, t in enumerate(TEXTS):
        same = stock[t][1] == owned[t][1]
        bad += not same
        ms_stock, ms_owned = (
            statistics.median(results[t]["stock"]),
            statistics.median(results[t]["owned"]),
        )
        div = next(
            (i for i, (x, y) in enumerate(zip(stock[t][1], owned[t][1])) if x != y),
            None,
        )
        if div is not None:
            print(
                f"FLIP prompt {n}: first differing step {div}, stock top-2 logit gap there {stock[t][3][div]:.5f} (bf16 ulp at logit ~20 is 0.125)",
                flush=True,
            )
        upto = div if div is not None else len(stock[t][4])
        flips = sum(
            a_ != b_
            for sa, sb in zip(stock[t][4][:upto], owned[t][4][:upto])
            for a_, b_ in zip(sa, sb)
        )
        total = sum(len(sa) for sa in stock[t][4][:upto])
        kls = [
            float(mx.sum(mx.exp(r) * (r - q)).item())
            for r, q in zip(stock[t][5][:upto], owned[t][5][:upto])
        ]
        print(
            f"KLD prompt {n}: mean {statistics.mean(kls):.2e} median {statistics.median(kls):.2e} max {max(kls):.2e} over {upto} steps (stock || owned, same contexts)",
            flush=True,
        )
        print(
            f"EXPERTS prompt {n}: {flips} of {total} expert-choice sets differ over {upto} steps",
            flush=True,
        )
        print(
            f"PROMPT {n}: stock {ms_stock * 1e3:.2f} ms ({1 / ms_stock:.1f} tok/s), owned {ms_owned * 1e3:.2f} ms ({1 / ms_owned:.1f} tok/s), "
            f"{100 * (ms_stock / ms_owned - 1):+.0f}%, tokens {'equal' if same else 'DIFFER'}, first-step top logprob {stock[t][2]:.5f} vs {owned[t][2]:.5f}",
            flush=True,
        )
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
