"""Is the ragged decode attention row-invariant at D = 128 (Qwen2.5 / Llama shapes)?

For random bf16 slot buffers with ragged lengths, one launch over R rows must give every row the bits a launch over that
row alone gives (``impl`` per_head, GQA G = 7 or 8). Also: ``mx.fast.rope`` with a per-row offset vector must equal the
same call with that row's int offset.

  dense_kernel_probe.py --out F.jsonl [--heads 16 --kv-heads 2 --dim 128] [--rows 1 2 4 8]
"""

from __future__ import annotations

import argparse
import json
import sys


def row_invariant(attend, rows, lengths, heads, kv_heads, dim, cap, seed=0, dtype=None):
    """True per row when ``attend`` over all ``rows`` equals ``attend`` over that row alone.

    ``attend(q, k_buf, v_buf, lengths, slots)``: q [B, H, 1, D], buffers [S, HKV, CAP, D], lengths [B], slots [B]."""
    import mlx.core as mx

    dtype = dtype or mx.bfloat16
    mx.random.seed(seed)
    k = mx.random.normal((rows, kv_heads, cap, dim)).astype(dtype)
    v = mx.random.normal((rows, kv_heads, cap, dim)).astype(dtype)
    q = mx.random.normal((rows, heads, 1, dim)).astype(dtype)
    lens = mx.array(lengths, dtype=mx.int32)
    slots = mx.arange(rows, dtype=mx.int32)
    together = attend(q, k, v, lens, slots)
    mx.eval(together)
    out = []
    for b in range(rows):
        alone = attend(q[b : b + 1], k, v, lens[b : b + 1], slots[b : b + 1])
        mx.eval(alone)
        out.append(bool(mx.array_equal(alone, together[b : b + 1]).item()))
    return out


def kernel_attend(scale):
    from yunshu_engine.kernels import ragged_attention as ra

    def attend(q, k, v, lens, slots):
        n = [int(x) for x in lens.tolist()]
        return ra.ragged_decode_attention(
            q,
            k,
            v,
            lens,
            scale,
            max_length=max(n),
            row_lengths=tuple(n),
            slots=slots,
            impl="auto",
        )

    return attend


def rope_invariant(rows, heads, dim, base=1e6, seed=0, dtype=None):
    import mlx.core as mx

    mx.random.seed(seed)
    x = mx.random.normal((rows, heads, 1, dim)).astype(dtype or mx.bfloat16)
    offsets = [37 + 211 * b for b in range(rows)]
    vec = mx.fast.rope(
        x,
        dim,
        traditional=False,
        base=base,
        scale=1.0,
        offset=mx.array(offsets, dtype=mx.int32),
    )
    mx.eval(vec)
    return [
        bool(
            mx.array_equal(
                vec[b : b + 1],
                mx.fast.rope(
                    x[b : b + 1],
                    dim,
                    traditional=False,
                    base=base,
                    scale=1.0,
                    offset=offsets[b],
                ),
            ).item()
        )
        for b in range(rows)
    ]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    p.add_argument("--heads", type=int, default=16)
    p.add_argument("--kv-heads", type=int, default=2)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--rows", type=int, nargs="+", default=[1, 2, 4, 8])
    a = p.parse_args(argv)
    ok = True
    with open(a.out, "x") as fh:
        import mlx.core as mx

        for dtype in (mx.bfloat16, mx.float16):
            for rows in a.rows:
                lengths = [300 + 977 * b for b in range(rows)]
                cap = max(lengths) + 64
                att = row_invariant(
                    kernel_attend(a.dim**-0.5),
                    rows,
                    lengths,
                    a.heads,
                    a.kv_heads,
                    a.dim,
                    cap,
                    dtype=dtype,
                )
                rope = rope_invariant(rows, a.heads, a.dim, dtype=dtype)
                row = dict(
                    dtype=str(dtype),
                    rows=rows,
                    attention=att,
                    rope=rope,
                    ok=all(att) and all(rope),
                )
                ok &= row["ok"]
                fh.write(json.dumps(row) + "\n")
                print(json.dumps(row), flush=True)
        fh.write(json.dumps(dict(complete=True, ok=ok)) + "\n")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
