"""Accuracy of the oMLX routed-MoE kernels against an fp32 reference, per MoE block of a loaded Flash-Next checkpoint.

For one-token decode inputs (and verify windows) recorded from a short real generation: the stock block, the kernel and an fp32
reference (fp32 router softmax / top-k, dequantized experts, fp32 math) each give an output; the table is the relative L2 error of the
stock block and of the kernel against the reference, grouped by the experts' bits and by input rows. A kernel error above the
stock block's is a kernel arithmetic defect; equal errors mean the kernel is just another rounding. Run under gpuq:
``python scripts/research/fn_moe_accuracy.py MODEL``."""

from __future__ import annotations

import asyncio
import collections
import sys

import mlx.core as mx


def _deq(layer, expert=None):
    w, s, b = layer["weight"], layer["scales"], layer["biases"]
    if expert is not None:
        w, s, b = w[expert], s[expert], b[expert]
    return mx.dequantize(w, s, b, group_size=layer.group_size, bits=layer.bits).astype(
        mx.float32
    )


def reference_moe(block, x):
    """fp32 output of a Qwen4 sparse MoE block for ``x`` [rows, hidden]: exact router, dequantized experts and shared expert."""
    xf = x.astype(mx.float32)
    router = block["gate"]["weight"].astype(mx.float32)
    probs = mx.softmax(xf @ router.T, axis=-1)
    k = block.top_k
    order = mx.argsort(probs, axis=-1)[..., ::-1][..., :k]
    scores = mx.take_along_axis(probs, order, axis=-1)
    if block.norm_topk_prob:
        scores = scores / scores.sum(axis=-1, keepdims=True)
    sw = block["switch_mlp"]
    rows = []
    order_l = order.tolist()
    for r in range(xf.shape[0]):
        y = mx.zeros((xf.shape[-1],), dtype=mx.float32)
        for j, e in enumerate(order_l[r]):
            g = _deq(sw["gate_proj"], e) @ xf[r]
            u = _deq(sw["up_proj"], e) @ xf[r]
            h = (g * mx.sigmoid(g)) * u
            y = y + scores[r, j] * (_deq(sw["down_proj"], e) @ h)
        rows.append(y)
    y = mx.stack(rows)
    sh = block["shared_expert"]
    g = xf @ _deq(sh["gate_proj"]).T
    u = xf @ _deq(sh["up_proj"]).T
    shared = (g * mx.sigmoid(g) * u) @ _deq(sh["down_proj"]).T
    gate = mx.sigmoid(xf @ _deq(block["shared_expert_gate"]).T)
    return y + gate * shared


def rel_err(a, ref):
    a = a.astype(mx.float32).reshape(ref.shape)
    return float(mx.linalg.norm(a - ref) / (mx.linalg.norm(ref) + 1e-12))


def summarize(rows):
    """rows: (bits, n_rows, stock_err, kernel_err) -> {(bits, n_rows): (count, mean stock, mean kernel)}."""
    acc: dict = collections.defaultdict(list)
    for bits, n, se, ke in rows:
        acc[(bits, n)].append((se, ke))
    return {
        key: (len(v), sum(a for a, _ in v) / len(v), sum(b for _, b in v) / len(v))
        for key, v in sorted(acc.items())
    }


def analyze(records, kernel_decode, kernel_window, stock):
    out = []
    for block, x in records:
        n = x.shape[0]
        ref = reference_moe(block, x)
        want = stock(block, x)
        got = kernel_decode(block, x[None]) if n == 1 else kernel_window(block, x)
        if got is None:
            out.append(
                (
                    block["switch_mlp"]["gate_proj"].bits,
                    n,
                    rel_err(want, ref),
                    float("nan"),
                )
            )
            continue
        out.append(
            (
                block["switch_mlp"]["gate_proj"].bits,
                n,
                rel_err(want, ref),
                rel_err(got, ref),
            )
        )
    return out


async def main(path: str) -> None:
    from mlx_vlm.models.qwen3_5_moe.language import Qwen3_5MoeSparseMoeBlock

    from yunshu_engine.arch.qwen4.kernels import omlx_decode as od
    from yunshu_engine.engine import Engine
    from yunshu_engine.mlx_executor import get_mlx_executor
    from yunshu_engine.types import EngineConfig

    eng = Engine(path, EngineConfig(prefill_step_size=512))
    await eng.start()
    try:
        seen: dict = {}
        real = od.routed_decode_plan, od.verify_window_plan

        def keep(fn):
            def wrapped(block, x):
                rows = x.size // x.shape[-1]
                # the first call of a segment is eager; later ones run inside mx.compile tracing (their inputs have no primitive)
                seen.setdefault((id(block), min(rows, 2)), (block, x.reshape(rows, -1)))
                return fn(block, x)

            return wrapped

        # the fused chain forward calls the kernels, not block.__call__: record at their plan lookups
        from yunshu_engine.arch.qwen4 import flashnext

        flashnext._SEGMENTS.clear()  # the load probe warmed them: a warm segment's next call is an mx.compile trace
        od.routed_decode_plan, od.verify_window_plan = (keep(real[0]), keep(real[1]))
        try:
            await eng.generate(
                messages=[
                    {
                        "role": "user",
                        "content": "Write a Python function that merges two sorted lists, with comments.",
                    }
                ],
                max_tokens=48,
                temperature=0.0,
            )
        finally:
            od.routed_decode_plan, od.verify_window_plan = real
        records = list(seen.values())
        print("recorded", len(records), "block inputs", flush=True)

        def work():
            rows = analyze(
                records,
                od.decode_moe,
                od.verify_moe,
                lambda b, x: Qwen3_5MoeSparseMoeBlock.__call__(b, x[None])[0],
            )
            for key, (n, se, ke) in summarize(rows).items():
                print(
                    f"bits={key[0]} rows={key[1]} blocks={n} stock_err={se:.5f} kernel_err={ke:.5f}",
                    flush=True,
                )

        await asyncio.get_running_loop().run_in_executor(get_mlx_executor(), work)
    finally:
        await eng.stop()


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1]))
