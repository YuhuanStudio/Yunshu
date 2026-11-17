"""Digests of the GDN partial-accept replay outputs (state and conv tail) on fixed seeded inputs and real shapes.

Run in two trees (before and after the replay unification, PU-3) and diff the output: every line must be equal
bit for bit. The old tree exposes ``tree_verify.replay_path`` / ``replay_path_tail`` and ``dflash_fast.GateRows``;
the new tree exposes ``gdn_replay.GdnRows``. Run through gpuq (a few seconds):

  PYTHONPATH=<tree>/python python scripts/research/pu3_replay_digest.py
"""

from __future__ import annotations

import hashlib
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from yunshu_engine.arch.qwen35 import dflash_fast, tree_verify as tv

SHAPES = {"27b": (16, 48, 128, 128), "small": (2, 4, 128, 64)}
PATHS = {
    32: [[0], [0, 1], [0, 3, 4], list(range(32)), [0, 5, 9, 14, 20, 31]],
    64: [[0, 2], list(range(40)), list(range(64)), [0, 7, 33, 34, 60]],
}


def digest(*arrays) -> str:
    h = hashlib.sha256()
    for a in arrays:
        mx.eval(a)
        h.update(str(a.shape).encode() + str(a.dtype).encode() + np.array(a.astype(mx.float32) if a.dtype == mx.bfloat16 else a).tobytes())
    return h.hexdigest()[:20]


def main() -> None:
    old_api = hasattr(tv, "replay_path")
    if not old_api:
        from yunshu_engine.arch.qwen35.kernels import gdn_replay
    print("api", "old" if old_api else "new")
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
        channels = 2 * hk * dk + hv * dv
        for width, paths in PATHS.items():
            mx.random.seed(width)
            pk = mx.random.normal((1, width, hk, dk)).astype(mx.bfloat16)
            pv = mx.random.normal((1, width, hv, dv)).astype(mx.bfloat16)
            pa = mx.random.normal((1, width, hv)).astype(mx.bfloat16)
            pb = mx.random.normal((1, width, hv)).astype(mx.bfloat16)
            state = mx.random.normal((1, hv, dv, dk)).astype(mx.float32)
            conv_prev = mx.random.normal((1, 3, channels)).astype(mx.bfloat16)
            mixed = mx.random.normal((1, width, channels)).astype(mx.bfloat16)
            g, beta = dflash_fast._gate_values(pa, pb, layer.A_log, layer.dt_bias)
            for path in paths:
                m = len(path)
                path_arr = mx.array(path + [0] * (width - m), dtype=mx.int32)
                count_arr = mx.array([m], dtype=mx.int32)
                conv_idx = mx.array(([0, 1, 2] + [3 + r for r in path])[-3:], dtype=mx.int32)
                tag = f"{name} W{width} m{m}"
                if width <= 32:  # the tree verify's kernels (gates in the kernel) read at most one simdgroup of rows
                    if old_api:
                        s = tv.replay_path(layer, state, (pk, pv, pa, pb), path_arr, count_arr)
                        s2, t2 = tv.replay_path_tail(layer, state, (pk, pv, pa, pb), path_arr, count_arr, conv_prev, mixed, conv_idx)
                    else:
                        rows = gdn_replay.GdnRows(pk, pv, pa, pb)
                        s = rows.replay(layer, state, path_arr, count_arr)
                        s2, t2 = rows.replay_tail(layer, state, path_arr, count_arr, conv_prev, mixed, conv_idx)
                    print(tag, "tree", digest(s), digest(s2, t2))
                if old_api:
                    rows = dflash_fast.GateRows(pk, pv, pa, pb, g, beta)
                else:
                    rows = gdn_replay.GdnRows(pk, pv, pa, pb, g, beta)
                s = rows.replay(layer, state, path_arr, count_arr)
                s2, t2 = rows.replay_tail(layer, state, path_arr, count_arr, conv_prev, mixed, conv_idx)
                print(tag, "dflash", digest(s), digest(s2, t2))


if __name__ == "__main__":
    main()
