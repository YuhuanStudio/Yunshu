"""Call layer 0 of the SERVED engine model and of a clean mlx-lm load of the same checkpoint with the same input, mask and a fresh cache:
``python -m tests.support.zeroadapt_layer_probe TYPE``. Then swap the engine layer's attention / MLP wrappers back to the model's own modules one at
a time and print which swap makes the output equal to the clean layer's."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path


def main() -> int:
    import mlx.core as mx
    import numpy as np
    from mlx_lm.models.cache import RotatingKVCache
    from mlx_lm.utils import load_model

    from tests.support import zeroadapt_census as census
    from tests.support.cpu_serve import serve
    from yunshu_engine.blocks import bind

    mx.set_default_device(mx.cpu)
    t = sys.argv[1]
    out = Path(tempfile.mkdtemp(prefix="zeroadapt-lp-")) / t
    assert census.build(t, out) is None
    clean, _ = load_model(out, lazy=False)
    clean_layer = clean.model.layers[0]
    hidden = int(clean_layer.self_attn.q_proj.weight.shape[1])
    x = mx.array(
        np.random.default_rng(0).standard_normal((1, 13, hidden)).astype("float32")
    )
    with serve(out) as (client, engine):
        lm = (
            engine._model.language_model
            if hasattr(engine._model, "language_model")
            else engine._model
        )
        layer = lm.model.layers[0]
        print(
            "engine layer 0 attention:",
            type(layer.self_attn).__name__,
            "mlp:",
            type(layer.mlp).__name__,
        )

        def call(l):
            cache = RotatingKVCache(max_size=64)
            res = l(x, "causal", cache)
            res = res[0] if isinstance(res, tuple) else res
            mx.eval(res)
            return np.asarray(res)

        want = call(clean_layer)

        def rel(got):
            return float(np.abs(got - want).max()) / max(
                float(np.abs(want).max()), 1e-9
            )

        print(f"engine layer vs clean layer: {rel(call(layer)):.3e}")
        attn, mlp = layer.self_attn, layer.mlp
        layer.self_attn = bind.unwrapped(attn)
        print(f"  attention unwrapped: {rel(call(layer)):.3e}")
        layer.mlp = bind.unwrapped(mlp)
        print(f"  attention + mlp unwrapped: {rel(call(layer)):.3e}")
        layer.self_attn, layer.mlp = attn, mlp
    return 0


if __name__ == "__main__":
    sys.exit(main())
