"""N-1: does installing the omlx_q4 GDN prework patch change the Qwen3.5 (27B) GDN path?

One process, tiny qwen35 checkpoint: logits of a prefill + decode steps (A) stock, (B) with the omlx (q8) prework patch
the 27B run has, (C) B plus the omlx_q4 patch Flash-Next now installs. C must equal B bit for bit.
``gpuq submit --label n1-q4-shared -- python scripts/research/q4_patch_shared_class_probe.py [CKPT]``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from yunshu_verify import paths as host  # noqa: E402  (machine paths: one source)

CKPT = str(host.MODELS_SECONDARY / "tiny/qwen35")


def verdict(a: list, b: list, c: list) -> dict:
    return {"B_equals_C": b == c, "A_equals_B": a == b, "A_equals_C": a == c}


def production_start() -> None:
    """The round driver installs the lossless q/k default before any kernel renders (driver.py); a probe must too,
    else the first kernel build (lazy, in the first decode) changes stock prefill math mid-run."""
    from yunshu_engine.kernels.gdn_qk_eps import install_lossless_default

    install_lossless_default()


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

    from yunshu_engine.kernels.omlx_q4 import gdn_prework as q4

    production_start()
    model, _ = load(ckpt)
    lm = model.language_model
    from yunshu_engine.kernels.gdn_qk_eps import install_lossless_default
    from yunshu_engine.kernels.model_bindings import prepare

    install_lossless_default(lm)
    verifier = prepare(lm)
    mx.random.seed(3)
    prompt = mx.random.randint(0, 1000, (1, 24))
    a = logits_run(lm, prompt, 8)
    layer = next(m for m in lm.modules() if type(m).__name__ == "Qwen3_5GatedDeltaNet")
    applied = bool(q4.apply_qwen35_gdn_prework_patch(lm, verifier))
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


def q8_state(ckpt: str) -> int:
    """Diagnostic: which q8-patch operation changes later prefill logits (prefill-only vs decode runs, weights hashed)."""
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_vlm.utils import load

    from yunshu_engine.kernels.omlx import gdn_prework as q8

    production_start()
    model, _ = load(ckpt)
    lm = model.language_model
    from yunshu_engine.kernels.gdn_qk_eps import install_lossless_default
    from yunshu_engine.kernels.model_bindings import prepare

    install_lossless_default(lm)
    verifier = prepare(lm)
    mx.random.seed(3)
    prompt = mx.random.randint(0, 1000, (1, 24))

    def wsum():
        flat = tree_flatten(lm.parameters())
        return sum(float(mx.sum(v.astype(mx.float32))) for _, v in flat), len(flat)

    def prefill():
        return logits_run(lm, prompt, 0)[0]

    def diff(x, y):
        return max(abs(p - q) for p, q in zip(x, y, strict=True))

    a = prefill()
    logits_run(lm, prompt, 2)  # stock decode run, then stock prefill again
    out_stock = {"A_afterStockDecode": diff(a, prefill())}
    junk = [mx.random.normal((1024, 1024)) for _ in range(8)]
    mx.eval(junk)
    del junk
    out_stock["A_afterJunk"] = diff(a, prefill())
    w0 = wsum()
    applied = bool(q8.apply_qwen35_gdn_prework_patch(lm, verifier))
    out = {"applied": applied, "w_before": w0, **out_stock}
    saved = q8._qwen35_decode_eligible
    q8._qwen35_decode_eligible = lambda *a, **k: False
    logits_run(lm, prompt, 1)
    out["P_after_decode_branch_off"] = diff(a, prefill())
    q8._qwen35_decode_eligible = saved
    layer = next(m for m in lm.modules() if type(m).__name__ == "Qwen3_5GatedDeltaNet")
    dt = layer.conv1d.weight.dtype
    qkv = mx.random.normal((1, 1, layer.conv_dim)).astype(dt)
    cs = mx.random.normal((1, 3, layer.conv_dim)).astype(dt)
    sc = mx.array(0.1, dtype=dt)
    mx.eval(
        q8.gdn_prework_fused(
            qkv,
            cs,
            layer.conv1d.weight,
            sc,
            sc,
            layer.num_k_heads,
            layer.num_v_heads,
            layer.head_k_dim,
            layer.head_v_dim,
        )
    )
    out["P_after_kernel_alone"] = diff(a, prefill())
    p1 = prefill()
    p2 = prefill()
    out["A_P1"], out["P1_P2"] = diff(a, p1), diff(p1, p2)
    out["w_after_prefill"] = wsum()
    logits_run(lm, prompt, 1)
    out["w_after_decode1"] = wsum()
    p3 = prefill()
    out["A_P3"], out["P1_P3"] = diff(a, p3), diff(p1, p3)
    names = [k for k, _ in tree_flatten(lm.parameters())]
    out["extra_attrs"] = sorted(
        {
            k
            for m in lm.modules()
            for k in vars(m)
            if k.startswith("_fused") or "plan" in k or "cache" in k.lower()
        }
    )
    out["n_params"] = len(names)
    print(json.dumps(out), flush=True)
    return 0


def main(ckpt: str) -> int:
    import mlx.core as mx
    from mlx_vlm.utils import load

    from yunshu_engine.kernels.omlx import gdn_prework as q8
    from yunshu_engine.kernels.omlx_q4 import gdn_prework as q4

    production_start()
    model, _ = load(ckpt)
    lm = model.language_model
    from yunshu_engine.kernels.gdn_qk_eps import install_lossless_default
    from yunshu_engine.kernels.model_bindings import prepare

    install_lossless_default(lm)
    verifier = prepare(lm)
    mx.random.seed(3)
    prompt = mx.random.randint(0, 1000, (1, 24))
    a = logits_run(lm, prompt, 8)
    a2 = logits_run(lm, prompt, 8)
    applied_q8 = bool(q8.apply_qwen35_gdn_prework_patch(lm, verifier))
    b = logits_run(lm, prompt, 8)
    b2 = logits_run(lm, prompt, 8)
    applied_q4 = bool(q4.apply_qwen35_gdn_prework_patch(lm, verifier))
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
    if len(sys.argv) > 2 and sys.argv[2] == "q8state":
        sys.exit(q8_state(sys.argv[1]))
    if len(sys.argv) > 2 and sys.argv[2] == "q4only":
        sys.exit(q4_only(sys.argv[1]))
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else CKPT))
