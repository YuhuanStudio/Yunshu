"""Where does an Inkling-2-Mini decode step go? Stock classes, one row, T=1 steps after a 512-token prompt (no Yunshu engine).

    inkling2_decode_split.py --model DIR [--steps 64]                (gpuq only)

Per step: `build` = the host time to run the model call and build the lazy graph (Python, no GPU wait), `wait` = the time to evaluate
it (GPU plus whatever the host still has to encode). A step whose build time is close to its whole time is host-bound (graph
construction and kernel launches), not bandwidth-bound. Also prints the roofline: bytes read per token from the checkpoint's own tensors
(attention and head in bf16, NVFP4 / MXFP8 experts, 8 routed per layer application, 48 applications) against the bandwidth given.
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
import time


def roofline(model, bandwidth_gbs: float) -> dict:
    """Bytes per token: every parameter array of the language model once per layer application it takes part in (looped layers x3),
    experts counted for the 8 routed of 128."""
    from mlx.utils import tree_flatten

    lm = model.language_model
    cfg = lm.config
    loop = cfg.loop_config
    visits = {i: 1 for i in range(cfg.num_hidden_layers)}
    if loop is not None:
        for i in range(loop.core_start, loop.core_end):
            visits[i] = loop.num_passes
    total = 0.0
    for name, arr in tree_flatten(lm.parameters()):
        n = arr.nbytes
        parts = name.split(".")
        layer = None
        if "layers" in parts:
            layer = int(parts[parts.index("layers") + 1])
        mult = visits.get(layer, 1) if layer is not None else 1
        if "switch_mlp" in name:
            n = n * cfg.num_experts_per_tok / cfg.n_routed_experts
        if name.endswith("embed_tokens.weight"):
            n = 0  # a row lookup, not a read of the table
        total += n * mult
    gb = total / 2**30
    return {
        "gib_per_token": round(gb, 3),
        "ceiling_tps": round(bandwidth_gbs / (total / 1e9), 1),
    }


def main() -> int:
    import mlx.core as mx
    from mlx_vlm import load

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument(
        "--bandwidth-gbs", type=float, default=614.0
    )  # M5 Max 40-core: ~614 GB/s peak
    a = ap.parse_args()
    model, processor = load(os.path.expandvars(a.model))
    tok = getattr(processor, "tokenizer", processor)
    lm = model.language_model
    print("ROOFLINE", roofline(model, a.bandwidth_gbs), flush=True)
    prompt = tok.apply_chat_template(
        [
            {
                "role": "user",
                "content": "The quick brown fox jumps over the lazy dog. " * 40
                + "What is 2+3?",
            }
        ],
        tokenize=False,
        add_generation_prompt=True,
    )
    ids = tok.encode(prompt, add_special_tokens=False)[:512]
    cache = model.make_cache()
    out = lm(mx.array(ids)[None], cache=cache)
    logits = getattr(out, "logits", out)
    mx.eval(logits, [c.state for c in cache if hasattr(c, "state")])
    token = mx.argmax(logits[:, -1], axis=-1)

    def step(token, fn):
        t0 = time.perf_counter()
        out = fn(token[:, None])
        logits = getattr(out, "logits", out)
        nxt = mx.argmax(logits[:, -1], axis=-1)
        t1 = time.perf_counter()
        mx.eval(nxt)
        t2 = time.perf_counter()
        return nxt, t1 - t0, t2 - t1

    for name, fn in (("plain", lambda x: lm(x, cache=cache)),):
        build, wait, total = [], [], []
        tk = token
        for i in range(a.steps + 8):
            tk, b, w = step(tk, fn)
            if i >= 8:
                build.append(b)
                wait.append(w)
                total.append(b + w)
        med = statistics.median(total)
        print(
            f"STEP {name}: total {med * 1e3:.2f} ms ({1 / med:.1f} tok/s), build {statistics.median(build) * 1e3:.2f} ms, "
            f"wait {statistics.median(wait) * 1e3:.2f} ms",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
