"""Primitive count of one Inkling decode step's lazy graph (what MLX would dispatch, before any eval), per primitive name, owned or stock.

    inkling2_graph_count.py MODEL_DIR [--owned]          (the tiny checkpoint on the helper through m3run; the real model through gpuq)

The graph is built for one T=1 step after a short prefill and exported with mx.export_to_dot; every node label is a primitive (Custom kernels, Matmul,
QuantizedMatmul, Add ...). A node is roughly one Metal dispatch (fused compiled kernels count once)."""

from __future__ import annotations

import collections
import os
import re
import sys
import tempfile


def main() -> int:
    import mlx.core as mx
    from mlx_vlm import load

    path = sys.argv[1]
    model, _ = load(os.path.expandvars(path))
    if "--owned" in sys.argv:
        from yunshu_engine.arch.inkling2.attention import install

        install(model)
    lm = model.language_model
    cache = model.make_cache()
    out = lm(mx.array(list(range(200, 232)))[None], cache=cache)
    mx.eval(getattr(out, "logits", out))
    out = lm(mx.array([[5]]), cache=cache)
    logits = getattr(out, "logits", out)
    with tempfile.NamedTemporaryFile("w+", suffix=".dot") as f:
        mx.export_to_dot(f, logits)
        f.seek(0)
        text = f.read()
    labels = re.findall(r'label\s*="([^"]+)"', text)
    count = collections.Counter(re.sub(r"\s.*", "", lab) for lab in labels)
    n_layers = len(lm.model.layers)
    print(
        f"GRAPH nodes {len(labels)} (the model has {n_layers} layers, 1 application each in this tiny/real stack: x applications for loops)"
    )
    for name, n in count.most_common(25):
        print(f"GRAPH {name}: {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
