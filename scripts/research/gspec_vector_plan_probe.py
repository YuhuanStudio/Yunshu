"""Probe whether stock MLX SDPA with several causal query rows equals the same rows run one at a time.

For every (head dim D, GQA factor g, key length n, window rows T) case:
  (a) stock = sdpa(q[T rows], k[:n], v[:n], mask="causal")  (window bottom-right aligned at the end of n keys)
  (b) row_i = sdpa(q[row i], keys up to position n-(T-1-i), no mask), concatenated over i.
Reports exact equality of (a) and (b), per-row equality, and the max abs difference.

Usage:
  python scripts/research/gspec_vector_plan_probe.py [--out FILE] [--device-note TEXT]
"""

import argparse
import json
import time

import mlx.core as mx

KV_HEADS = 4
HEAD_DIMS = (64, 96, 128, 256)
GQA = (1, 4, 7, 8)
KEY_LENS = (127, 255, 512, 1023, 1024, 1025, 2048, 4095, 4096, 4097, 8192, 16384, 32768)
WINDOW_ROWS = (2, 3, 4, 5, 8)
MAX_ROWS_TIMES_GQA = 32  # stock vector kernel budget: T * g <= 32


def run_case(d: int, g: int, n: int, t: int, seed: int) -> dict:
    mx.random.seed(seed)
    q = mx.random.normal((1, KV_HEADS * g, t, d)).astype(mx.bfloat16)
    k = mx.random.normal((1, KV_HEADS, n, d)).astype(mx.bfloat16)
    v = mx.random.normal((1, KV_HEADS, n, d)).astype(mx.bfloat16)
    scale = d**-0.5

    stock = mx.fast.scaled_dot_product_attention(
        q, k[:, :, :n], v[:, :, :n], scale=scale, mask="causal"
    )
    rows = []
    for i in range(t):
        kv_len = n - (t - 1 - i)
        rows.append(
            mx.fast.scaled_dot_product_attention(
                q[:, :, i : i + 1],
                k[:, :, :kv_len],
                v[:, :, :kv_len],
                scale=scale,
            )
        )
    split = mx.concatenate(rows, axis=2)
    mx.eval(stock, split)

    equal = bool(mx.array_equal(stock, split).item())
    diff = mx.abs(stock.astype(mx.float32) - split.astype(mx.float32))
    max_abs = float(mx.max(diff).item())
    rows_equal = [
        bool(mx.array_equal(stock[:, :, i : i + 1], rows[i]).item()) for i in range(t)
    ]
    return {"equal": equal, "rows_equal": rows_equal, "max_abs": max_abs}


def cases():
    for d in HEAD_DIMS:
        for g in GQA:
            for n in KEY_LENS:
                for t in WINDOW_ROWS:
                    if t * g <= MAX_ROWS_TIMES_GQA:
                        yield d, g, n, t


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", help="append JSON lines to this file as well as stdout")
    ap.add_argument(
        "--device-note", default=None, help="copied into every JSON line as 'device'"
    )
    args = ap.parse_args()

    out_fh = open(args.out, "a") if args.out else None
    first_fail = {}  # (D, g) -> smallest n where any T fails
    try:
        seed = 1
        for d, g, n, t in cases():
            seed += 1
            t0 = time.time()
            res = run_case(d, g, n, t, seed)
            line = {
                "D": d,
                "g": g,
                "n": n,
                "T": t,
                "equal": res["equal"],
                "rows_equal": res["rows_equal"],
                "max_abs": res["max_abs"],
                "sec": round(time.time() - t0, 3),
                "device": args.device_note,
            }
            text = json.dumps(line)
            print(text, flush=True)
            if out_fh:
                out_fh.write(text + "\n")
                out_fh.flush()
            if not res["equal"]:
                key = (d, g)
                if key not in first_fail or n < first_fail[key]:
                    first_fail[key] = n
    finally:
        if out_fh:
            out_fh.close()

    print(
        "# smallest n at which any T first fails (rows: D, cols: g); '-' = never fails"
    )
    print("D\\g " + "".join(f"{g:>8}" for g in GQA))
    for d in HEAD_DIMS:
        cells = []
        for g in GQA:
            n = first_fail.get((d, g))
            cells.append(f"{'-' if n is None else n:>8}")
        print(f"{d:<4}" + "".join(cells))


if __name__ == "__main__":
    main()
