"""Compare the oMLX and omlx_q4 copies of the GDN ``replay_state`` bit for bit (PU-3b).

Both modules are imported in one process, fed the same seeded random inputs, and their
``replay_state(layer, base, rows, keep)`` outputs are compared with ``mx.array_equal``.
Shapes follow ``record_block`` in the oMLX module: k ``[1, W, Hk, Dk]``, v ``[1, W, Hv, Dv]``,
a and b ``[1, W, Hv]`` in bf16; base fp32 ``[1, Hv, Dv, Dk]``; keep ``[1]`` int32 with every
recorded prefix length m in 1..W. Run through the locked helper:

  scripts/dev/m3run --committed -- python scripts/research/pu3b_replay_state_digest.py
"""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx

from yunshu_engine.arch.qwen35.kernels.omlx import qwen35_gdn_verify_fused as a
from yunshu_engine.arch.qwen35.kernels.omlx_q4 import qwen35_gdn_verify_fused as b

SHAPES = {"27b": (16, 48, 128, 128), "small": (2, 4, 128, 64)}
WIDTHS = (2, 5, 8, 16)


def main() -> None:
    for name, (hk, hv, dk, dv) in SHAPES.items():
        mx.random.seed(11)
        layer = SimpleNamespace(
            num_k_heads=hk,
            num_v_heads=hv,
            head_k_dim=dk,
            head_v_dim=dv,
            A_log=mx.random.normal((hv,)).astype(mx.bfloat16),
            dt_bias=mx.random.normal((hv,)).astype(mx.bfloat16),
        )
        for width in WIDTHS:
            mx.random.seed(11 + width)
            k = mx.random.normal((1, width, hk, dk)).astype(mx.bfloat16)
            v = mx.random.normal((1, width, hv, dv)).astype(mx.bfloat16)
            pa = mx.random.normal((1, width, hv)).astype(mx.bfloat16)
            pb = mx.random.normal((1, width, hv)).astype(mx.bfloat16)
            base = mx.random.normal((1, hv, dv, dk)).astype(mx.float32)
            rows = (k, v, pa, pb)
            for m in range(1, width + 1):
                keep = mx.full((base.shape[0],), m, dtype=mx.int32)
                out_a = a.replay_state(layer, base, rows, keep)
                out_b = b.replay_state(layer, base, rows, keep)
                mx.eval(out_a, out_b)
                equal = bool(mx.array_equal(out_a, out_b).item())
                print(
                    f"{name} W={width} m={m} shape={tuple(out_a.shape)} a_vs_b array_equal={equal}"
                )


if __name__ == "__main__":
    main()
