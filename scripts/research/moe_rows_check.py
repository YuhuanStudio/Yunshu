"""J-1 (PU-8): is a MoE row's output independent of how many rows share the call?

For one MoE layer of a served Flash-Next checkpoint, feed the same rows alone and packed at R rows and bit-compare
each row, for (a) the upstream block (what a prefill span of any width runs today) and (b) the fused TensorFold
expert kernels (`tf_hc_forward._moe`, at most MAX_ROWS rows). Prints one line per (path, R) and exits nonzero
when a path that must be row-invariant is not, so a job failure is a finding, not a crash.

usage: moe_rows_check.py --model <checkpoint dir> [--rows 1,2,3,8,15,16,17,32,64,256] [--layer N]
"""

from __future__ import annotations

import argparse
import sys

DEFAULT_ROWS = (1, 2, 3, 8, 15, 16, 17, 32, 64, 256)


def make_inputs(max_rows: int, dim: int, seed: int = 7):
    """float32 numpy [max_rows, dim]: row i is the same whatever the pack size (a prefix of the same stream)."""
    import numpy as np

    rng = np.random.default_rng(seed)
    return (rng.standard_normal((max_rows, dim)) * 0.5).astype("float32")


def diff_rows(alone, packed):
    """(rows that differ bit-for-bit, max |d|) between two float arrays of equal shape [R, ...]."""
    import numpy as np

    a = np.asarray(alone, dtype="float32")
    p = np.asarray(packed, dtype="float32")
    if a.shape != p.shape:
        raise ValueError(f"shape {a.shape} != {p.shape}")
    per_row = (a != p).reshape(a.shape[0], -1).any(axis=1)
    return int(per_row.sum()), float(np.abs(a - p).max()) if a.size else 0.0


def find_moe(lm, layer: int | None):
    layers = lm.model.layers
    order = [layers[layer]] if layer is not None else layers
    for lyr in order:
        mlp = getattr(lyr, "mlp", None)
        if mlp is not None and hasattr(mlp, "switch_mlp"):
            return mlp
    raise SystemExit("no MoE layer found")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", default=",".join(map(str, DEFAULT_ROWS)))
    ap.add_argument("--layer", type=int, default=None)
    ap.add_argument("--device", default="gpu")
    a = ap.parse_args()
    import mlx.core as mx

    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    from fn_split_bisect import load_served

    lm = load_served(a.model)
    mlp = find_moe(lm, a.layer)
    dim = int(lm.model.args.hidden_size)
    rows = [int(r) for r in a.rows.split(",")]
    x = mx.array(make_inputs(max(rows), dim)).astype(mx.bfloat16)
    mx.eval(x)

    def upstream(block):
        return mlp(block[None])[0]

    from yunshu_engine.arch.qwen4.kernels import tf_hc_forward as tfh
    from yunshu_engine.arch.qwen4.kernels.tf_flash_next.base import MAX_ROWS

    def fused(block):
        got = tfh._moe(mlp, block)
        if got is None:
            return None
        return got[1][0]  # Y [R, k + 1, D]

    from yunshu_engine.arch.qwen4.kernels.tf_flash_next import experts

    def fused_any(block):
        """The fused expert kernels at any row count (the router in MAX_ROWS-row pieces)."""
        plan = tfh._moe_plan(mlp)
        if plan is None:
            return None
        logits = experts.router(block, plan["router"])
        y, _, _ = tfh._grouped(
            experts, plan, plan["sw"], plan["se"], block, logits, None
        )
        return y

    bad = 0
    for name, fn in (
        ("upstream", upstream),
        ("fused", fused),
        ("fused_any", fused_any),
    ):
        for r in rows:
            block = x[:r]
            packed = fn(block)
            if packed is None:
                print(
                    f"{name:9s} R={r:<4d} not engaged (rows > {MAX_ROWS} or disabled)",
                    flush=True,
                )
                continue
            parts = [fn(x[i : i + 1]) for i in range(r)]
            alone = mx.concatenate(parts, axis=0)
            mx.eval(alone, packed)
            n, m = diff_rows(alone.astype(mx.float32), packed.astype(mx.float32))
            print(
                f"{name:9s} R={r:<4d} rows differing from the row alone: {n}/{r}  max|d| {m:.3e}",
                flush=True,
            )
            if name in ("fused", "fused_any") and n:
                bad += 1

    def routed(block):
        """The upstream block without its shared expert: router, top-k and the routed experts' NAX gather."""
        gates = mx.softmax(mlp.gate(block), axis=-1, precise=True)
        k = mlp.top_k
        inds = mx.stop_gradient(mx.argpartition(gates, kth=-k, axis=-1)[..., -k:])
        scores = mx.take_along_axis(gates, inds, axis=-1)
        if mlp.norm_topk_prob:
            scores = scores / scores.sum(axis=-1, keepdims=True)
        return (mlp.switch_mlp(block, inds) * scores[..., None]).sum(axis=-2)

    def shared(block):
        """Only the shared expert (its gate scale applied)."""
        return mlp._shared_expert_scale(block) * mlp.shared_expert(block)

    # the aligned plan's question for the upstream (NAX gather) block: is a 64-row block the same inside a longer run?
    for name, fn in (("upstream", upstream), ("routed", routed), ("shared", shared)):
        for r in [r for r in rows if r > 64 and r % 64 == 0]:
            packed = fn(x[:r])
            mx.eval(packed)
            n, worst = 0, 0.0
            for lo in range(0, r, 64):
                ref = fn(x[lo : lo + 64])
                mx.eval(ref)
                rows_off, m = diff_rows(
                    ref.astype(mx.float32), packed[lo : lo + 64].astype(mx.float32)
                )
                n += rows_off
                worst = max(worst, m)
            print(
                f"{name}_blocks R={r:<5d} 64-row blocks differing from the block alone: {n}/{r} rows  max|d| {worst:.3e}",
                flush=True,
            )
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
