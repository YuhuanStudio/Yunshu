"""Where does a qwen3_5_moe (35B-A3B class) decode token go? Whole-step time, then per block type with an eval after every
block (sync overhead included: read the ratios) and the routed experts' achieved bandwidth against their byte floor.

  python modm_moe_decode_profile.py --model DIR --ctx 1024 --steps 48 --out OUT_DIR

Blocks timed: GDN layer attention (linear_attn), full attention (self_attn), the whole MoE block (mlp), the routed
experts alone (mlp.switch_mlp), the shared expert, the router. Run through gpuq only. Writes OUT_DIR/profile.json.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

import mlx.core as mx

BYTES_PER_PARAM = 0.5625  # 4-bit, group 64, fp16 scale + bias


def load(path: Path):
    try:
        from mlx_lm import load as lm_load

        model, tok = lm_load(str(path))
        return model, tok, "mlx_lm"
    except Exception as exc:  # the family may live in mlx-vlm only
        print("mlx_lm load failed:", type(exc).__name__, exc)
        from mlx_vlm import load as vlm_load

        model, proc = vlm_load(str(path))
        return model, getattr(proc, "tokenizer", proc), "mlx_vlm"


def language_model(model):
    return getattr(model, "language_model", model)


def make_cache(model, lm):
    if hasattr(lm, "make_cache"):
        return lm.make_cache()
    from mlx_lm.models.cache import make_prompt_cache

    return make_prompt_cache(lm)


def layers_of(lm):
    inner = getattr(lm, "model", lm)
    return list(inner.layers)


class Timer:
    def __init__(self):
        self.ms = defaultdict(list)

    def wrap(self, owner, name: str, label: str):
        module = getattr(owner, name, None)
        if module is None:
            return
        cls = type(module)
        original = cls.__call__

        def call(self, *args, **kw):
            t0 = time.perf_counter()
            out = original(self, *args, **kw)
            mx.eval(out)
            timer.ms[label].append((time.perf_counter() - t0) * 1000.0)
            return out

        # per-instance wrapper: a one-off subclass swapped in place (restored by process exit)
        module.__class__ = type(cls.__name__, (cls,), {"__call__": call})


timer = Timer()


def step_ms(lm, cache, token, steps):
    out = []
    for _ in range(steps):
        t0 = time.perf_counter()
        logits = lm(token, cache=cache)
        if not isinstance(logits, mx.array):
            logits = logits.logits
        token = mx.argmax(logits[:, -1:], axis=-1)
        mx.eval(token)
        out.append((time.perf_counter() - t0) * 1000.0)
    return out, token


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=48)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    model, tok, loader = load(args.model)
    lm = language_model(model)
    cfg = json.loads((args.model / "config.json").read_text())
    text = cfg.get("text_config", cfg)
    hidden, inter = text["hidden_size"], text["moe_intermediate_size"]
    topk = text["num_experts_per_tok"]
    expert_bytes = topk * 3 * hidden * inter * BYTES_PER_PARAM
    ids = (tok.encode("The sea is wide and the sky is high. ") * (args.ctx // 6 + 1))[
        : args.ctx
    ]
    cache = make_cache(model, lm)
    for i in range(0, len(ids), 512):
        lm(mx.array([ids[i : i + 512]]), cache=cache)
        mx.eval([c.state for c in cache if hasattr(c, "state")])
    token = mx.array([[ids[-1]]])
    warm, token = step_ms(lm, cache, token, 8)
    whole, token = step_ms(lm, cache, token, args.steps)
    result: dict = {
        "loader": loader,
        "ctx": args.ctx,
        "whole_step_ms": {
            "median": statistics.median(whole),
            "min": min(whole),
            "n": len(whole),
        },
        "routed_expert_bytes_per_layer": expert_bytes,
    }
    for layer in layers_of(lm):
        timer.wrap(layer, "linear_attn", "gdn")
        timer.wrap(layer, "self_attn", "attention")
        timer.wrap(layer, "mlp", "moe_block")
        mlp = getattr(layer, "mlp", None)
        if mlp is not None:
            timer.wrap(mlp, "switch_mlp", "routed_experts")
            timer.wrap(mlp, "shared_expert", "shared_expert")
            timer.wrap(mlp, "gate", "router")
    timer.ms.clear()
    per, token = step_ms(lm, cache, token, args.steps)
    blocks = {}
    for label, ms in timer.ms.items():
        per_step = len(ms) / args.steps
        blocks[label] = {
            "calls_per_step": per_step,
            "median_call_ms": statistics.median(ms),
            "total_ms_per_step": sum(ms) / args.steps,
        }
    if "routed_experts" in blocks:
        t = blocks["routed_experts"]["median_call_ms"] / 1000.0
        blocks["routed_experts"]["achieved_GBps"] = (
            expert_bytes / t / 1e9 if t > 0 else None
        )
    result["synced_step_ms"] = statistics.median(per)
    result["blocks"] = blocks
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "profile.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
