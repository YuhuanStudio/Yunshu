"""Is the large-KL step of the attention side copies a path bug or quantization? One prompt, one token sequence, four arms.

    inkling2_attn_quant_step.py --model DIR [--prompt 1] [--steps 64] [--focus 61]       (gpuq only)

The token sequence is the greedy decode of the owned lossless stack (option off). Every arm replays it teacher-forced from the same prefill and
records its log-probabilities per step: `stock` (no owned modules), `owned` (option off), `q8g64` (8-bit side copies, group 64), `q8g32` (group 32)
and `q6g64`. Reported per arm against `owned` and against `stock`: mean / max KL(reference || arm), steps with KL above 0.05, and at the focus
step the reference's top-1 / top-2 probabilities and each arm's argmax and probability of the reference's top token. If `stock` also leaves `owned`
at the focus step it is a path bug; if only the side copies do, and group 32 shrinks it, it is quantization granularity."""

from __future__ import annotations

import argparse
import importlib
import os
import statistics
import sys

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
    from yunshu_engine.blocks import owned as owned_mod

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt", type=int, default=1)
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--focus", type=int, default=61)
    a = ap.parse_args()
    model, processor = load(os.path.expandvars(a.model))
    tok = getattr(processor, "tokenizer", processor)
    lm = model.language_model
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": TEXTS[a.prompt]}],
        tokenize=False,
        add_generation_prompt=True,
    )
    ids = tok.encode(prompt, add_special_tokens=False)[:512]

    def run(forced=None):
        cache = model.make_cache()
        out = lm(mx.array(ids)[None], cache=cache)
        token = mx.argmax(getattr(out, "logits", out)[:, -1], axis=-1)
        mx.eval(token)
        first = int(token.item())
        tokens, logps = [], []
        for i in range(a.steps):
            feed = mx.array(
                [
                    first
                    if i == 0
                    else (forced[i - 1] if forced is not None else tokens[-1])
                ]
            )
            out = lm(feed[:, None], cache=cache)
            step = getattr(out, "logits", out)[:, -1].astype(mx.float32)
            token = mx.argmax(step, axis=-1)
            mx.eval(token)
            tokens.append(int(token.item()))
            logps.append(step - mx.logsumexp(step, axis=-1, keepdims=True))
        mx.eval(logps)
        return tokens, logps

    for name in ("attention", "residual", "moe"):
        importlib.import_module(f"yunshu_engine.arch.inkling2.{name}").install(model)
    tokens, owned = run()
    arms = {"owned": owned}
    _, again = run(tokens)  # the teacher-forced owned replay equals its free run
    print(
        "CHECK owned replay equals owned free run:",
        all(bool(mx.array_equal(x, y).item()) for x, y in zip(owned, again)),
        flush=True,
    )
    for label, bits, group in (("q8g64", 8, 64), ("q8g32", 8, 32), ("q6g64", 6, 64)):
        attention._Side.GROUP = group
        attention.set_decode_quant(model, bits)
        arms[label] = run(tokens)[1]
    attention.set_decode_quant(model, None)
    attention._Side.GROUP = 64
    owned_mod.release_all()
    arms["stock"] = run(tokens)[1]

    def kl(r, q):
        return float(mx.sum(mx.exp(r) * (r - q)).item())

    for ref_name in ("owned", "stock"):
        ref = arms[ref_name]
        for name, lp in arms.items():
            if name == ref_name:
                continue
            kls = [kl(r, q) for r, q in zip(ref, lp)]
            f = a.focus if a.focus < len(kls) else len(kls) - 1
            top = mx.topk(ref[f].reshape(-1), 2)
            print(
                f"ARM {name} vs {ref_name}: KL mean {statistics.mean(kls):.2e} median {statistics.median(kls):.2e} max {max(kls):.2e} at step {max(range(len(kls)), key=kls.__getitem__)}; "
                f"steps above 0.05: {sum(k > 0.05 for k in kls)}; step {f}: KL {kls[f]:.3f}, ref top-2 probs {float(mx.exp(top[0]).item()):.3f} / {float(mx.exp(top[1]).item()):.3f}, "
                f"arm argmax {int(mx.argmax(lp[f]).item())} (p {float(mx.exp(mx.max(lp[f])).item()):.3f}), ref argmax {int(mx.argmax(ref[f]).item())} (arm p of it {float(mx.exp(lp[f].reshape(-1)[int(mx.argmax(ref[f]).item())]).item()):.3g})",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
