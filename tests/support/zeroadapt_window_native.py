"""Does the sliding-window block's ``native`` call compute what the module's own forward computes?

``python -m tests.support.zeroadapt_window_native TYPE``          the census tiny of TYPE (mlx-lm classes, CPU)
``python -m tests.support.zeroadapt_window_native --dir DIR``      an existing checkpoint (real weights: mlx-vlm load, its dtype, default device)

For each attention layer the probe binds as ``sliding_window_attention`` (up to ``--layers`` of them, plus the first global layer for
reference) it calls the module and ``SlidingWindowAttention.bind(module, cfg).native`` on the same random input, each with its own fresh
rotating cache, for a prompt-length call then two one-token calls on the same caches, and prints the largest difference relative to the output scale.
Shared-KV layers (no k_proj) are reported as skipped."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path


def _layers_of(model):
    lm = getattr(model, "language_model", model)
    body = getattr(lm, "model", lm)
    return list(body.layers), lm


def main() -> int:
    import mlx.core as mx
    import numpy as np

    from yunshu_engine.blocks.attn_window import SlidingWindowAttention

    args = sys.argv[1:]
    n_layers = 3
    if "--layers" in args:
        i = args.index("--layers")
        n_layers = int(args[i + 1])
        del args[i : i + 2]
    if args[0] == "--dir":
        out = Path(args[1])
        from mlx_vlm import load

        model, _ = load(str(out))
        from mlx_lm.models.cache import RotatingKVCache
    else:
        from mlx_lm.models.cache import RotatingKVCache
        from mlx_lm.utils import load_model

        from tests.support import zeroadapt_census as census

        mx.set_default_device(mx.cpu)
        out = Path(tempfile.mkdtemp(prefix="zeroadapt-win-")) / args[0]
        assert census.build(args[0], out) is None
        model, _ = load_model(out, lazy=False)
    cfg = json.loads((out / "config.json").read_text())
    cfg = cfg.get("text_config") or cfg
    layers, _lm = _layers_of(model)
    rng = np.random.default_rng(0)
    done = 0
    for i, layer in enumerate(layers):
        att = getattr(layer, "self_attn", None)
        if att is None or not getattr(att, "is_sliding", False):
            continue
        if not hasattr(att, "k_proj"):
            print(f"layer {i}: skipped (shared-KV layer, no k_proj)")
            continue
        if done >= n_layers:
            break
        done += 1
        try:
            block = SlidingWindowAttention.bind(att, cfg, i)
        except Exception as exc:  # noqa: BLE001
            print(f"layer {i}: bind refused: {exc}")
            continue
        hidden = (
            int(att.q_proj.weight.shape[1])
            if att.q_proj.weight.ndim == 2
            and "uint" not in str(att.q_proj.weight.dtype)
            else int(cfg["hidden_size"])
        )
        dtype = (
            att.o_proj.weight.dtype
            if "int" not in str(att.o_proj.weight.dtype)
            else mx.float32
        )
        xs = [
            mx.array(rng.standard_normal((1, n, hidden)).astype("float32")).astype(
                dtype
            )
            for n in (13, 1, 1)
        ]

        def run(call, xs=xs, window=block.window):
            cache = RotatingKVCache(max_size=window)
            outs = []
            for x in xs:
                mask = "causal" if x.shape[1] > 1 else None
                res = call(x, mask, cache)
                res = res[0] if isinstance(res, tuple) else res
                mx.eval(res)
                outs.append(np.asarray(res.astype(mx.float32)))
            return outs

        own = run(lambda x, m, c: att(x, m, c))
        nat = run(lambda x, m, c: block.native(x, m, c))
        rel = [
            float(np.abs(a - b).max()) / max(float(np.abs(a).max()), 1e-9)
            for a, b in zip(own, nat, strict=True)
        ]
        print(
            f"layer {i} window {block.window} dtype {dtype}: relative max diff prefill {rel[0]:.3e}, decode {rel[1]:.3e} {rel[2]:.3e}"
        )
        # the layer's MLP through the block the engine would bind, against the module's own call
        from yunshu_engine.arch.plan_probes.mlp import mlp_kind
        from yunshu_engine.blocks import registry

        choice = mlp_kind(layer.mlp, cfg, i)
        print(f"layer {i} mlp kind {choice.kind} {choice.unsupported}")
        if choice.kind != "other":
            mblock = registry.bind("mlp", choice.kind, layer.mlp, cfg, i)
            xm = xs[0]
            a = np.asarray(layer.mlp(xm).astype(mx.float32))
            b = np.asarray(mblock.native(xm).astype(mx.float32))
            print(
                f"layer {i} mlp native vs module: relative max diff {float(np.abs(a - b).max()) / max(float(np.abs(a).max()), 1e-9):.3e}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
