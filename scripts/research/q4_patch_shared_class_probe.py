"""N-1: does installing the omlx_q4 GDN prework patch change the Qwen3.5 (27B) GDN path?

One process, tiny qwen35 checkpoint: logits of a prefill + decode steps (A) stock, (B) with the omlx (q8) prework patch
the 27B run has, (C) B plus the omlx_q4 patch Flash-Next now installs. C must equal B bit for bit.
``gpuq submit --label n1-q4-shared -- python scripts/research/q4_patch_shared_class_probe.py [CKPT]``.
"""

from __future__ import annotations

import json
import sys

CKPT = "/Volumes/Micron/models/tiny/qwen35"


def verdict(a: list, b: list, c: list) -> dict:
    return {"B_equals_C": b == c, "A_equals_B": a == b, "A_equals_C": a == c}


def logits_run(lm, prompt, steps: int) -> list:
    import mlx.core as mx

    cache = lm.make_cache()
    rows = []
    out = lm(prompt, cache=cache).logits
    mx.eval(out)
    rows.append(out[0, -1].tolist())
    # teacher-forced decode tokens: a near-tie argmax in a random tiny model must not make runs diverge
    forced = [(7 * i + 3) % 1000 for i in range(steps)]
    for t in forced:
        out = lm(mx.array([[t]]), cache=cache).logits
        mx.eval(out)
        rows.append(out[0, -1].tolist())
    return rows


def q4_only(ckpt: str) -> int:
    """Diagnostic: stock, then the q4 patch alone (no q8): which stage first changes the logits."""
    import mlx.core as mx
    from mlx_vlm.utils import load

    from yunshu_engine.arch.qwen35.kernels.omlx_q4 import qwen35_gdn_prework as q4

    model, _ = load(ckpt)
    lm = model.language_model
    mx.random.seed(3)
    prompt = mx.random.randint(0, 1000, (1, 24))
    a = logits_run(lm, prompt, 8)
    layer = next(m for m in lm.modules() if type(m).__name__ == "Qwen3_5GatedDeltaNet")
    applied = bool(q4.apply_qwen35_gdn_prework_patch())
    e = logits_run(lm, prompt, 8)
    steps = [
        max(abs(p - q) for p, q in zip(r, t, strict=True))
        for r, t in zip(a, e, strict=True)
    ]
    print(
        json.dumps(
            {
                "mode": "q4_only",
                "applied_q4": applied,
                "is_qwen4_gdn": q4._is_qwen4_gdn(layer),
                "A_E_per_step": steps,
            }
        ),
        flush=True,
    )
    return 0


def main(ckpt: str) -> int:
    import mlx.core as mx
    from mlx_vlm.utils import load

    from yunshu_engine.arch.qwen35.kernels.omlx import qwen35_gdn_prework as q8
    from yunshu_engine.arch.qwen35.kernels.omlx_q4 import qwen35_gdn_prework as q4

    model, _ = load(ckpt)
    lm = model.language_model
    mx.random.seed(3)
    prompt = mx.random.randint(0, 1000, (1, 24))
    a = logits_run(lm, prompt, 8)
    a2 = logits_run(lm, prompt, 8)
    applied_q8 = bool(q8.apply_qwen35_gdn_prework_patch())
    b = logits_run(lm, prompt, 8)
    b2 = logits_run(lm, prompt, 8)
    applied_q4 = bool(q4.apply_qwen35_gdn_prework_patch())
    c = logits_run(lm, prompt, 8)
    c2 = logits_run(lm, prompt, 8)

    def per_step(x, y):
        """max |diff| of the prefill logits (index 0) and of every decode step"""
        return [
            max(abs(p - q) for p, q in zip(r, t, strict=True))
            for r, t in zip(x, y, strict=True)
        ]

    result = {
        "per_step_max_abs": {
            "A_B": per_step(a, b),
            "B_C": per_step(b, c),
            "A_C": per_step(a, c),
            "B_B2": per_step(b, b2),
            "C_C2": per_step(c, c2),
            "B2_C": per_step(b2, c),
        },
        "A_repeat_equal": a == a2,
        "max_abs_B_C": max(
            abs(x - y)
            for r, t in zip(b, c, strict=True)
            for x, y in zip(r, t, strict=True)
        ),
        "applied_q8": applied_q8,
        "applied_q4": applied_q4,
        **verdict(a, b, c),
    }
    print(json.dumps(result), flush=True)
    return 0 if applied_q8 and applied_q4 and result["B_equals_C"] else 1


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] == "q4only":
        sys.exit(q4_only(sys.argv[1]))
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else CKPT))
