"""Where does a DFlash2 drafter's acceptance go? Teacher-forced draft accuracy of the real target + drafter under conditioning variants (one process, M5 via gpuq).

    qwen4_dflash_diag.py --model DIR --drafter DIR --out F [--ctx 1800] [--anchors 28]

The target runs the text once per target-hidden reduction (``stream_mean`` and ``next_layer_mix``) capturing the layers the drafter taps
(and their neighbours), with its own greedy next token at every position. For anchors spread over the text, the drafter drafts a block from
the features of the positions before the anchor and its block is compared with the target's greedy tokens: depth-k accuracy and the mean
accepted length (1 + the leading matches). Variants: reduction x tap shift (ids -1 / 0 / +1) x context end (before the anchor / including
its position) x causal draft blocks (as declared / bidirectional). The variant that restores an acceptance length near the drafter's card
(4.4 to 4.7) names the conditioning mismatch. Writes one JSON file ending with ``"complete": true``; exits 1 on any exception.
"""

from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import sys
import traceback
from pathlib import Path

BLOCK = 8


def leading_matches(draft, target) -> int:
    """How many leading positions of ``draft`` equal ``target`` (the accepted draft tokens of a greedy verify)."""
    n = 0
    for d, t in zip(draft, target, strict=False):
        if d != t:
            break
        n += 1
    return n


def summarize(rows: list[tuple[list[int], list[int]]]) -> dict:
    """(draft, target) pairs -> depth-k accuracy and the mean accepted length (1 + leading matches)."""
    if not rows:
        raise ValueError("no anchors")
    depth = BLOCK - 1
    acc = [
        sum(1 for d, t in rows if len(d) > k and d[k] == t[k]) / len(rows)
        for k in range(depth)
    ]
    al = 1 + sum(leading_matches(d, t) for d, t in rows) / len(rows)
    return {
        "n": len(rows),
        "accept_length": round(al, 3),
        "depth_accuracy": [round(a, 3) for a in acc],
    }


def text_for(path: Path, chars: int) -> str:
    return path.read_text()[:chars]


async def run(args) -> dict:
    import mlx.core as mx
    from mlx_vlm.speculative.drafters import load_drafter

    from yunshu_engine import settings, spec_select
    from yunshu_engine.arch.qwen4 import dflash as q4d
    from yunshu_engine.engine import Engine
    from yunshu_engine.types import EngineConfig

    settings.set_override("YUNSHU_APC_MEMORY_GB", 1.0)
    engine = Engine(str(args.model), EngineConfig(prefill_step_size=512))
    await engine.start()
    lm = engine._model.language_model
    tokenizer = engine._tokenizer
    ids = tokenizer.encode(text_for(Path(args.text), 60000))[: args.ctx]
    n = len(ids)
    loaded = spec_select.loader_drafter_dir(args.drafter, engine._config)
    drafter, kind = load_drafter(loaded)
    spec_select.apply_declared_attention(drafter, loaded)
    drafter.bind(engine._model)
    taps = list(drafter.config.target_layer_ids)
    shifts = (-1, 0, 1)
    wanted = sorted(
        {t + s for t in taps for s in shifts if 0 <= t + s < len(lm.model.layers) - 1}
    )
    res: dict = {
        "kind": "qwen4_dflash_diag",
        "tokens": n,
        "taps": taps,
        "drafter": kind,
        "variants": [],
        "complete": False,
    }

    features: dict[str, dict[int, mx.array]] = {}
    target_next = None
    for reduction in ("stream_mean", "next_layer_mix"):
        lm.model._yunshu_draft_reduction = reduction
        cache = lm.make_cache()
        per_layer: dict[int, list] = {i: [] for i in wanted}
        logits_argmax = []
        for start in range(0, n, 128):
            chunk = mx.array([ids[start : start + 128]])
            out, _ = q4d.capture_forward(lm, chunk, cache, wanted)
            for layer, feat in zip(wanted, out.hidden_states, strict=True):
                per_layer[layer].append(feat)
            logits_argmax.append(mx.argmax(out.logits, axis=-1))
            mx.eval(*[x for v in per_layer.values() for x in v], logits_argmax[-1])
        features[reduction] = {
            layer: mx.concatenate(v, axis=1) for layer, v in per_layer.items()
        }
        if target_next is None:
            target_next = mx.concatenate(logits_argmax, axis=1)[0].tolist()
    lm.model._yunshu_draft_reduction = "stream_mean"
    window = int(getattr(drafter.config, "sliding_window", 2048) or 2048) - 1

    anchors = list(
        range(300, n - BLOCK - 1, max(1, (n - BLOCK - 301) // args.anchors))
    )[: args.anchors]
    print(
        f"{n} tokens, {len(anchors)} anchors, taps {taps}, shifts {shifts}", flush=True
    )
    for reduction, shift, ctx_incl, causal in itertools.product(
        ("stream_mean", "next_layer_mix"), shifts, (0, 1), (True, False)
    ):
        for layer in drafter.layers:
            layer.self_attn.is_causal = causal
        feat = features[reduction]
        rows = []
        for p in anchors:
            end = p + ctx_incl
            hidden = mx.concatenate(
                [feat[t + shift][:, max(0, end - window) : end] for t in taps], axis=-1
            )
            cache = drafter.make_cache()
            draft = drafter.draft_block(
                int(ids[p]),
                hidden,
                cache,
                BLOCK,
                lambda x: mx.argmax(x, axis=-1),
                mx.int32,
            )
            rows.append((draft[0].tolist(), target_next[p : p + BLOCK - 1]))
        row = {
            "reduction": reduction,
            "shift": shift,
            "context_includes_anchor": bool(ctx_incl),
            "causal": causal,
            **summarize(rows),
        }
        res["variants"].append(row)
        print(json.dumps(row), flush=True)
    res["complete"] = True
    await engine.stop()
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--drafter", required=True)
    ap.add_argument("--text", default="CHANGELOG.md")
    ap.add_argument("--ctx", type=int, default=1800)
    ap.add_argument("--anchors", type=int, default=28)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    try:
        res = asyncio.run(run(args))
    except BaseException as e:  # noqa: BLE001
        traceback.print_exc()
        res = {
            "kind": "qwen4_dflash_diag",
            "complete": False,
            "error": f"{type(e).__name__}: {str(e)[:300]}",
        }
    args.out.write_text(json.dumps(res, indent=1))
    return 0 if res.get("complete") else 1


if __name__ == "__main__":
    sys.exit(main())
