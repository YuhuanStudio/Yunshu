"""Digests of the GDN replay and window-recurrence outputs on fixed seeded inputs and real shapes (PU-3).

Run in two trees (before and after a unification) and diff the output: every line must be equal bit for bit.
The tree-agnostic parts: ``GdnRows`` replay / replay_tail, and ``FastShape.gdn_forward`` (the precomputed-gates window).
The parts that moved between trees are reached through whichever API the tree has (``gdn_replay.window`` /
``gdn_replay.gate_values`` after the window unification; ``tree_verify._gdn_kernel`` / ``dflash_fast._gate_values`` before).
Run through gpuq (a few seconds):

  PYTHONPATH=<tree>/python python scripts/research/pu3_replay_digest.py
"""

from __future__ import annotations

import hashlib
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from yunshu_engine.arch.qwen35 import dflash_fast
from yunshu_engine.arch.qwen35 import tree_verify as tv
from yunshu_engine.arch.qwen35.dflash_plan import FastShape
from yunshu_engine.arch.qwen35.kernels import gdn_replay

SHAPES = {"27b": (16, 48, 128, 128), "small": (2, 4, 128, 64)}
PATHS = {
    32: [[0], [0, 1], [0, 3, 4], list(range(32)), [0, 5, 9, 14, 20, 31]],
    64: [[0, 2], list(range(40)), list(range(64)), [0, 7, 33, 34, 60]],
}
# window parents: a chain and a branching tree (row i's parent is earlier), widths within and past one simdgroup
PARENTS = {
    "chain8": list(range(-1, 7)),
    "chain32": list(range(-1, 31)),
    "chain64": list(range(-1, 63)),
    "tree12": [-1, 0, 0, 1, 1, 2, 2, 3, 5, 5, 6, 8],
    "tree32": [-1] + [max(0, (i - 1) // 2) for i in range(1, 32)],
}


def digest(*arrays) -> str:
    h = hashlib.sha256()
    for a in arrays:
        mx.eval(a)
        h.update(
            str(a.shape).encode()
            + str(a.dtype).encode()
            + np.array(a.astype(mx.float32) if a.dtype == mx.bfloat16 else a).tobytes()
        )
    return h.hexdigest()[:20]


def gate_values(*args):
    return (getattr(gdn_replay, "gate_values", None) or dflash_fast._gate_values)(*args)


def raw_window(layer, state, q, k, v, a, b, parents):
    """The tree verify's window recurrence (gates computed in the kernel)."""
    if hasattr(gdn_replay, "window"):
        return gdn_replay.window(layer, state, q, k, v, a, b, parents)[0]
    hk, hv, dk, dv, w = (
        layer.num_k_heads,
        layer.num_v_heads,
        layer.head_k_dim,
        layer.head_v_dim,
        int(q.shape[1]),
    )
    (y,) = tv._gdn_kernel()(
        inputs=[state, layer.A_log, layer.dt_bias, q, k, v, a, b, parents],
        template=[
            ("InT", q.dtype),
            ("Hk", hk),
            ("Hv", hv),
            ("Dk", dk),
            ("Dv", dv),
            ("T", w),
        ],
        grid=(32, dv, hv),
        threadgroup=(32, 4, 1),
        output_shapes=[(1, w, hv, dv)],
        output_dtypes=[q.dtype],
    )
    return y


def main() -> None:
    print("window api", "new" if hasattr(gdn_replay, "window") else "old")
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
            g, beta = gate_values(pa, pb, layer.A_log, layer.dt_bias)
            print(name, f"W{width}", "gates", digest(g, beta))
            for path in paths:
                m = len(path)
                path_arr = mx.array(path + [0] * (width - m), dtype=mx.int32)
                count_arr = mx.array([m], dtype=mx.int32)
                conv_idx = mx.array(
                    ([0, 1, 2] + [3 + r for r in path])[-3:], dtype=mx.int32
                )
                tag = f"{name} W{width} m{m}"
                for kind, rows in (
                    (
                        "raw",
                        gdn_replay.GdnRows(pk, pv, pa, pb) if width <= 32 else None,
                    ),
                    ("pre", gdn_replay.GdnRows(pk, pv, pa, pb, g, beta)),
                ):
                    if rows is None:
                        continue
                    s = rows.replay(layer, state, path_arr, count_arr)
                    s2, t2 = rows.replay_tail(
                        layer, state, path_arr, count_arr, conv_prev, mixed, conv_idx
                    )
                    print(tag, "replay", kind, digest(s), digest(s2, t2))
        for pname, parents_list in PARENTS.items():
            w = len(parents_list)
            mx.random.seed(w + 5)
            q = mx.random.normal((1, w, hk, dk)).astype(mx.bfloat16)
            k = (0.1 * mx.random.normal((1, w, hk, dk))).astype(mx.bfloat16)
            v = mx.random.normal((1, w, hv, dv)).astype(mx.bfloat16)
            a = mx.random.normal((1, w, hv)).astype(mx.bfloat16)
            b = mx.random.normal((1, w, hv)).astype(mx.bfloat16)
            state = mx.random.normal((1, hv, dv, dk)).astype(mx.float32)
            parents = mx.array(parents_list, dtype=mx.int32)
            if w <= 32:
                print(
                    name,
                    pname,
                    "window raw",
                    digest(raw_window(layer, state, q, k, v, a, b, parents)),
                )
            depth = max(1, w - 1) if pname.startswith("chain") else 5
            shape = FastShape(parents, depth, is_chain=pname.startswith("chain"))
            y, rows = shape.gdn_forward(layer, state, q, k, v, a, b)
            print(
                name,
                pname,
                "window pre",
                digest(y),
                digest(rows.gates[0], rows.gates[1]),
            )


if __name__ == "__main__":
    main()
