"""Head-count generalisation of the tensor-unit QSA prefill kernel (M5 GPU; run only through gpuq).

For H in (16, 24) and T in (5, 64, 300): the new kernel vs an fp32 reference over each row's selected blocks, and
for H = 24 the new kernel vs the pre-change kernel (``git show HEAD:...``), which must be bit-equal. Fails fast.
"""

from __future__ import annotations

import subprocess
import sys
import types
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
KERNEL_REL = "python/yunshu_engine/arch/qwen4/kernels/qsa_sparse_prefill.py"
KV, D, TOPK, BLOCK = 2, 256, 512, 4
HEADS = (16, 24)
TS = (5, 64, 300)
KEYS = 2700
REF_TOL = 2e-2


def random_block_indices(rng, ends, topk=TOPK, block=BLOCK):
    """Per row: sorted distinct complete-block ids (< end // block), -1 padded to ``topk``."""
    out = np.full((1, len(ends), topk), -1, dtype=np.int32)
    for i, end in enumerate(ends):
        pick = np.sort(rng.permutation(int(end) // block)[:topk])
        out[0, i, : len(pick)] = pick
    return out


def reference(q, k, v, blocks, ends, scale):
    """fp32 attention over each row's selected blocks and tail tokens (q, k, v: numpy float32)."""
    heads, rows = q.shape[1], q.shape[2]
    group = heads // KV
    out = np.zeros((1, heads, rows, D), dtype=np.float32)
    for r in range(rows):
        sel = blocks[0, r][blocks[0, r] >= 0]
        ids = np.concatenate(
            [
                (sel[:, None] * BLOCK + np.arange(BLOCK)).ravel(),
                np.arange((ends[r] // BLOCK) * BLOCK, ends[r]),
            ]
        )
        for h in range(heads):
            s = (q[0, h, r] @ k[0, h // group][ids].T) * scale
            p = np.exp(s - s.max())
            out[0, h, r] = (p / p.sum()) @ v[0, h // group][ids]
    return out


def load_pre_change_module():
    """The kernel module as committed at HEAD (H = 24 only), loaded under another name."""
    src = subprocess.check_output(
        ["git", "-C", str(REPO), "show", f"HEAD:{KERNEL_REL}"], text=True
    )
    mod = types.ModuleType("qsa_sparse_prefill_pre_change")
    mod.__file__ = str(REPO / KERNEL_REL)
    exec(compile(src, f"HEAD:{KERNEL_REL}", "exec"), mod.__dict__)
    return mod


def main() -> int:
    import mlx.core as mx

    from yunshu_engine.arch.qwen4.kernels import qsa_sparse_prefill as qsp

    if not qsp.ready():
        print("FAIL: this GPU is not M5-class (qsp.ready() is False)")
        return 1
    old = load_pre_change_module()
    scale = D**-0.5
    rng = np.random.default_rng(11)
    for heads in HEADS:
        for rows in TS:
            ends = np.arange(KEYS - rows + 1, KEYS + 1, dtype=np.int32)
            blocks = random_block_indices(rng, ends)
            q = rng.normal(size=(1, heads, rows, D)).astype(np.float32)
            k = rng.normal(size=(1, KV, KEYS, D)).astype(np.float32)
            v = rng.normal(size=(1, KV, KEYS, D)).astype(np.float32)
            qb, kb, vb = (mx.array(a).astype(mx.bfloat16) for a in (q, k, v))
            bi, ne = mx.array(blocks), mx.array(ends[None])
            # the reference sees the bf16-rounded inputs the kernel reads
            qf, kf, vf = (np.array(a.astype(mx.float32)) for a in (qb, kb, vb))
            ref = reference(qf, kf, vf, blocks, ends, scale)
            got = qsp.attend(qb, kb, vb, bi, ne, scale)
            got_np = np.array(got.astype(mx.float32))
            err = float(np.abs(got_np - ref).max())
            print(f"H={heads} T={rows}: max abs diff vs fp32 reference {err:.4g}")
            if not np.isfinite(got_np).all() or err > REF_TOL:
                print(
                    f"FAIL: H={heads} T={rows} is not within {REF_TOL} of the fp32 reference"
                )
                return 1
            if heads == 24:
                pre = old.attend(qb, kb, vb, bi, ne, scale)
                same = bool(mx.array_equal(got, pre).item())
                diff = float(np.abs(got_np - np.array(pre.astype(mx.float32))).max())
                print(
                    f"H=24 T={rows}: vs pre-change kernel bit-equal={same} (max abs diff {diff:.4g})"
                )
                if not same:
                    print(f"FAIL: H=24 T={rows} differs from the pre-change kernel")
                    return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
