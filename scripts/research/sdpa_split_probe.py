"""P-2.1: is MLX's fused attention bit-equal for the rows of a prompt span prefilled in one call and in two?

Random q/k/v of a family's attention shape (``--heads/--kv-heads/--dim``). The whole prompt of ``--n`` rows is one call (keys 0..n);
the cut run computes the rows [c, n) as a second call whose keys are what the cache holds: all earlier keys for a full layer, the
last ``window - 1`` for a sliding layer (the rotating cache), with the mask built the way mlx-vlm builds it (array). Each variant
is compared row for row with the whole call: ``stock`` (the keys as the cache returns them), ``aligned`` (zero keys prepended so the
first key sits on a multiple of 64: ``split_attn``), for cuts on 64 boundaries. Exit 1 when an ``aligned`` or full-layer cell differs.

usage: sdpa_split_probe.py [--n 1400] [--cuts 64,576,704,1024] [--window 512] [--heads 8] [--kv-heads 2] [--dim 256]
"""

from __future__ import annotations

import argparse
import sys


def window_mask(
    q_start: int, rows: int, k_start: int, keys: int, window: int | None
) -> list[list[bool]]:
    """allowed[i][j]: query at absolute q_start+i may read the key at absolute k_start+j (causal, optional sliding window)."""
    out = []
    for i in range(rows):
        q = q_start + i
        out.append(
            [
                (k_start + j) <= q and (window is None or (k_start + j) > q - window)
                for j in range(keys)
            ]
        )
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1400)
    ap.add_argument("--cuts", default="64,576,704,1024")
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--kv-heads", type=int, default=2)
    ap.add_argument("--dim", type=int, default=256)
    a = ap.parse_args()
    import mlx.core as mx

    mx.random.seed(5)
    n, h, hk, d = a.n, a.heads, a.kv_heads, a.dim
    q = (mx.random.normal((1, h, n, d)) * 0.5).astype(mx.bfloat16)
    k = (mx.random.normal((1, hk, n, d)) * 0.5).astype(mx.bfloat16)
    v = (mx.random.normal((1, hk, n, d)) * 0.5).astype(mx.bfloat16)
    scale = d**-0.5
    bad = 0

    def sdpa(qq, kk, vv, mask):
        return mx.fast.scaled_dot_product_attention(qq, kk, vv, scale=scale, mask=mask)

    for window in (None, a.window):
        label = "full" if window is None else f"window{window}"
        whole_mask = mx.array(window_mask(0, n, 0, n, window))
        whole = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=scale, mask=whole_mask, force_fused=True
        )
        again = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=scale, mask=whole_mask, force_fused=True
        )
        print(
            f"{label}: whole fused repeat equal: {bool(mx.array_equal(whole, again).item())}",
            flush=True,
        )
        stock_whole = sdpa(q, k, v, whole_mask)
        print(
            f"{label}: whole stock == whole fused: {bool(mx.array_equal(whole, stock_whole).item())}",
            flush=True,
        )
        mx.eval(whole)
        for c in map(int, a.cuts.split(",")):
            # the FIRST span: rows [0, c) over keys [0, c) (what the first piece of a split prompt computes)
            for tag, force in (("head-stock", False), ("head-fused", True)):
                hm = mx.array(window_mask(0, c, 0, c, window))
                extra = {"force_fused": True} if force else {}
                got = mx.fast.scaled_dot_product_attention(
                    q[:, :, :c], k[:, :, :c], v[:, :, :c], scale=scale, mask=hm, **extra
                )
                same = bool(mx.array_equal(got, whole[:, :, :c]).item())
                print(
                    f"{label:10s} cut={c:5d} {tag:10s} rows={c}: {'equal' if same else 'DIFFERS'}",
                    flush=True,
                )
            rows = n - c
            held_start = 0 if window is None else max(0, c - (window - 1))
            for mode in (
                "stock",
                "aligned",
                "fused",
                "fused64",
                "fused128",
                "fused256",
                "fused512",
                "fused0",
            ):
                if (
                    mode in ("fused64", "fused128", "fused256", "fused512", "fused0")
                    and window is None
                ):
                    continue
                start = held_start
                if mode == "aligned":
                    start = held_start - (
                        held_start % 64
                    )  # absolute start on a boundary (zero keys where nothing is held)
                kk, vv = k[:, :, start:n], v[:, :, start:n]
                m = mx.array(window_mask(c, rows, start, n - start, window))
                if mode == "aligned" and start < held_start:
                    # positions before held_start are not held by the cache: zero them (masked anyway)
                    zero = mx.zeros((1, hk, held_start - start, d), dtype=mx.bfloat16)
                    kk = mx.concatenate([zero, k[:, :, held_start:n]], axis=2)
                    vv = mx.concatenate([zero, v[:, :, held_start:n]], axis=2)
                qq = q[:, :, c:n]
                if (
                    mode == "qpad"
                ):  # diagnostic: queries padded in front to the whole call's row count (same qL)
                    pad = mx.zeros((1, h, c, d), dtype=mx.bfloat16)
                    qq = mx.concatenate([pad, qq], axis=2)
                    m = mx.array(window_mask(0, n, start, n - start, window))
                if (
                    mode == "causal"
                ):  # the mask as a string (bottom-right aligned for qL < kL)
                    m = "causal"
                if mode.startswith("fused"):
                    # the pinned MLX's force_fused: the steel kernel whatever the query length; "fusedA" starts the keys on a multiple of A
                    if mode != "fused":
                        al = int(mode[5:])
                        start = 0 if al == 0 else held_start - held_start % al
                    kk, vv = k[:, :, start:n], v[:, :, start:n]
                    if start < held_start:
                        zero = mx.zeros(
                            (1, hk, held_start - start, d), dtype=mx.bfloat16
                        )
                        kk = mx.concatenate([zero, k[:, :, held_start:n]], axis=2)
                        vv = mx.concatenate([zero, v[:, :, held_start:n]], axis=2)
                    m = mx.array(window_mask(c, rows, start, n - start, window))
                    got = mx.fast.scaled_dot_product_attention(
                        qq, kk, vv, scale=scale, mask=m, force_fused=True
                    )
                else:
                    got = sdpa(qq, kk, vv, m)
                if mode == "qpad":
                    got = got[:, :, c:n]
                equal = bool(mx.array_equal(got, whole[:, :, c:n]).item())
                if not equal and mode == "aligned":
                    bad += 1
                print(
                    f"{label:10s} cut={c:5d} {mode:8s} rows={rows} keys={kk.shape[2]}: {'equal' if equal else 'DIFFERS'}",
                    flush=True,
                )
    print(f"sdpa_split_probe done: {bad} unexpected differences", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
