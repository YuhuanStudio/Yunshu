"""Quality and speed of the decode-only attention side copies (YUNSHU_DECODE_ATTN_QUANT) of Inkling-2-Mini.

    inkling2_attn_quant_eval.py --model DIR [--steps 64] [--bits 8,6] [--modules attention,residual,moe]       (gpuq only)

The dense reference is the lossless owned stack. Per prompt (about 512 tokens, three texts): a dense greedy decode of `steps` tokens records its tokens and
log-probabilities; each `bits` then replays the same tokens teacher-forced from the same prefill (prefill reads the dense weights) and reports the mean / max
KL(dense || quantized) per step and the top-1 agreement; then a free-running greedy decode times the step. Medians per prompt, dense and quantized
interleaved by rep."""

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

    from yunshu_engine.arch.inkling2 import attention

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--bits", default="8,6")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--modules", default="attention,residual,moe")
    a = ap.parse_args()
    model, processor = load(os.path.expandvars(a.model))
    tok = getattr(processor, "tokenizer", processor)
    lm = model.language_model
    for name in a.modules.split(","):
        importlib.import_module(f"yunshu_engine.arch.inkling2.{name}").install(model)

    def prompt_ids(text):
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False,
            add_generation_prompt=True,
        )
        return tok.encode(prompt, add_special_tokens=False)[:512]

    def decode(ids, forced=None):
        cache = model.make_cache()
        out = lm(mx.array(ids)[None], cache=cache)
        logits = getattr(out, "logits", out)[:, -1]
        token = mx.argmax(logits, axis=-1)
        mx.eval(token)
        tokens, logps, times = [], [], []
        for i in range(a.steps):
            t0 = time.perf_counter()
            feed = token if forced is None else mx.array([forced[i]])
            out = lm(feed[:, None], cache=cache)
            step = getattr(out, "logits", out)[:, -1].astype(mx.float32)
            token = mx.argmax(step, axis=-1)
            mx.eval(token)
            times.append(time.perf_counter() - t0)
            tokens.append(int(token.item()))
            logps.append(step - mx.logsumexp(step, axis=-1, keepdims=True))
        mx.eval(logps)
        return tokens, logps, statistics.median(times[8:])

    for n, text in enumerate(TEXTS):
        ids = prompt_ids(text)
        attention.set_decode_quant(model, None)
        ref_tokens, ref_logps, _ = decode(ids)
        # the token fed at step i is the one the dense decode produced at step i - 1 (the prefill's own argmax first)
        first = decode(ids)[0]
        assert first == ref_tokens
        cache = model.make_cache()
        out = lm(mx.array(ids)[None], cache=cache)
        first_token = int(mx.argmax(getattr(out, "logits", out)[:, -1], axis=-1).item())
        forced = [first_token, *ref_tokens[:-1]]
        for bits in (int(b) for b in a.bits.split(",")):
            attention.set_decode_quant(model, bits)
            q_tokens, q_logps, _ = decode(ids, forced=forced)
            kls = []
            agree = 0
            for r, q in zip(ref_logps, q_logps, strict=True):
                kls.append(float(mx.sum(mx.exp(r) * (r - q)).item()))
            worst = max(range(len(kls)), key=kls.__getitem__)
            top2 = mx.topk(ref_logps[worst].reshape(-1), 2)
            print(
                f"WORST prompt {n} bits {bits}: step {worst} KL {kls[worst]:.2f}, dense top-1 prob {float(mx.exp(top2[0]).item()):.3f}, top-2 prob {float(mx.exp(top2[1]).item()):.3f}, "
                f"dense token {ref_tokens[worst]}, quantized argmax {int(mx.argmax(q_logps[worst]).item())}, steps with KL above 0.05: {sum(k > 0.05 for k in kls)}",
                flush=True,
            )
            agree = sum(
                int(mx.argmax(r).item() == mx.argmax(q).item())
                for r, q in zip(ref_logps, q_logps, strict=True)
            )
            dense_t, quant_t = [], []
            for _ in range(a.reps):
                attention.set_decode_quant(model, None)
                dense_t.append(decode(ids)[2])
                attention.set_decode_quant(model, bits)
                quant_t.append(decode(ids)[2])
            d, q = statistics.median(dense_t), statistics.median(quant_t)
            print(
                f"QUANT prompt {n} bits {bits}: KL mean {statistics.mean(kls):.2e} median {statistics.median(kls):.2e} max {max(kls):.2e}; "
                f"top-1 agreement {agree}/{len(kls)}; dense {d * 1e3:.2f} ms ({1 / d:.1f} tok/s), quantized {q * 1e3:.2f} ms ({1 / q:.1f} tok/s), {100 * (d / q - 1):+.1f}%",
                flush=True,
            )
    attention.set_decode_quant(model, None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
