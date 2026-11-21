"""R-1.2 feasibility: a multi-row bf16 GEMV whose every row has the bits of MLX's one-row GEMV.

Stock ``x(1,K) @ W.T`` runs ``GEMVKernel`` (mlx gemv.h; bn=1, sn=32, tn=4): lane l of a simdgroup accumulates
k = i*128 + 4*l + {0..3} in float in that order, then ``simd_shuffle_down`` halves (16, 8, 4, 2, 1) and lane 0 rounds to
bf16. ``rows_gemv`` runs the same per-row arithmetic for R rows beside one read of W, so a row's bits cannot depend
on R. Stock at M>1 switches to a GEMM kernel whose rounding differs; this kernel is the row-invariant, weight-shared
alternative that equals the one-row stock bits.

usage: rowgemv_probe.py [--rows 1,2,4,8] [--reps 20]    (GPU: through gpuq)
"""

from __future__ import annotations

import argparse
import sys
import time

BM = 4  # simdgroups per threadgroup; arithmetic does not depend on it (bn = 1)
TM = 4  # output rows per lane group


def kernel_source(rows: int) -> str:
    """Metal body: out[r, n] for r < rows, one simdgroup per TM output columns."""
    return f"""
    constexpr int R = {rows};
    constexpr int TM_ = {TM};
    uint tg = threadgroup_position_in_grid.x;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    int n_out = N_;
    int k_in = K_;
    int out_row = (int(tg) * {BM} + int(sg)) * TM_;
    if (out_row >= n_out) return;
    out_row = out_row + TM_ <= n_out ? out_row : n_out - TM_;
    float acc[R][TM_];
    for (int r = 0; r < R; r++) for (int t = 0; t < TM_; t++) acc[r][t] = 0.0f;
    int n_iter = k_in / 128;
    int bn = int(lane) * 4;
    for (int i = 0; i < n_iter; i++) {{
        float v[R][4];
        for (int r = 0; r < R; r++)
            for (int j = 0; j < 4; j++) v[r][j] = static_cast<float>(x[r * k_in + bn + j]);
        for (int t = 0; t < TM_; t++) {{
            bfloat16_t inter[4];
            for (int j = 0; j < 4; j++) inter[j] = w[(out_row + t) * k_in + bn + j];
            for (int r = 0; r < R; r++)
                for (int j = 0; j < 4; j++) acc[r][t] += inter[j] * v[r][j];
        }}
        bn += 128;
    }}
    for (int r = 0; r < R; r++)
        for (int t = 0; t < TM_; t++)
            for (ushort s = 16; s >= 1; s >>= 1) acc[r][t] += simd_shuffle_down(acc[r][t], s);
    if (lane == 0)
        for (int r = 0; r < R; r++)
            for (int t = 0; t < TM_; t++) out[r * n_out + out_row + t] = static_cast<bfloat16_t>(acc[r][t]);
    """


def supported(n: int, k: int) -> bool:
    return k % 128 == 0 and n % TM == 0 and n >= TM


def rows_gemv(w, x):
    """x [R, K] bf16 @ w [N, K].T -> [R, N] bf16, each row equal to the one-row stock matmul."""
    import mlx.core as mx

    r, k = x.shape
    n = w.shape[0]
    assert supported(n, k)
    kern = mx.fast.metal_kernel(
        name=f"rows_gemv_r{r}_n{n}_k{k}",
        input_names=["w", "x"],
        output_names=["out"],
        source=kernel_source(r),
        header=f"constant int N_ = {n}; constant int K_ = {k};",
    )
    tgs = -(-n // (BM * TM))
    (out,) = kern(
        inputs=[w, x],
        grid=(tgs * 32 * BM, 1, 1),
        threadgroup=(32 * BM, 1, 1),
        output_shapes=[(r, n)],
        output_dtypes=[mx.bfloat16],
    )
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="1,2,4,8")
    ap.add_argument("--reps", type=int, default=20)
    a = ap.parse_args()
    import mlx.core as mx

    shapes = [  # gemma-4 e4b: q, k/v, o, gate/up, down, head
        (2048, 2560),
        (512, 2560),
        (2560, 2048),
        (10240, 2560),
        (2560, 10240),
        (262144, 2560),
    ]
    bad = 0
    for n, k in shapes:
        w = (mx.random.normal((n, k)) * 0.05).astype(mx.bfloat16)
        for rows in map(int, a.rows.split(",")):
            x = mx.random.normal((rows, k)).astype(mx.bfloat16)
            ref = mx.concatenate([x[i : i + 1] @ w.T for i in range(rows)], axis=0)
            got = rows_gemv(w, x)
            mx.eval(ref, got)
            eq = bool(mx.array_equal(ref, got))
            frac = float((ref == got).astype(mx.float32).mean())

            def bench(fn):
                mx.eval(fn())
                t = time.perf_counter()
                for _ in range(a.reps):
                    mx.eval(fn())
                return (time.perf_counter() - t) / a.reps * 1e3

            t_stock = bench(
                lambda: mx.concatenate(
                    [x[i : i + 1] @ w.T for i in range(rows)], axis=0
                )
            )
            t_new = bench(lambda: rows_gemv(w, x))
            print(
                f"N={n} K={k} rows={rows}: bit-equal={eq} (match {frac:.6f}) per-row stock {t_stock:.3f} ms, shared {t_new:.3f} ms",
                flush=True,
            )
            bad += not eq
    print("RESULT", "all bit-equal" if not bad else f"{bad} shapes differ", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
