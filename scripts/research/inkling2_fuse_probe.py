"""Does a row-concatenated bf16 matvec equal the separate matvecs bit for bit? Real Inkling-2-Mini shapes, one token row, random weights.

inkling2_fuse_probe.py                (small; runs on the helper through m3run, or on the M5 through gpuq)"""

from __future__ import annotations

import sys


def main() -> int:
    import mlx.core as mx

    w = 2304
    parts = {"q": 3072, "r": 384, "gate": 3072, "sink": 24, "k": 1024, "v": 1024}
    mx.random.seed(0)
    ws = {
        n: (mx.random.normal((o, w)) * 0.02).astype(mx.bfloat16)
        for n, o in parts.items()
    }
    bad = 0
    for order in (
        ("q", "r", "gate", "sink"),
        ("q", "r", "gate", "sink", "k", "v"),
        ("sink", "r", "q", "gate"),
    ):
        cat = mx.concatenate([ws[n] for n in order], axis=0)
        for t in range(20):
            x = mx.random.normal((1, 1, w)).astype(mx.bfloat16)
            rows = x @ cat.T
            at = 0
            for n in order:
                part = rows[..., at : at + parts[n]]
                at += parts[n]
                same = mx.array_equal(part, x @ ws[n].T).item()
                if not same:
                    bad += 1
                    if bad <= 6:
                        print(
                            "DIFF",
                            order,
                            n,
                            float(
                                mx.abs(
                                    part.astype(mx.float32)
                                    - (x @ ws[n].T).astype(mx.float32)
                                ).max()
                            ),
                        )
    print("PROBE differing (order, part, trial) cases:", bad)
    return 0


if __name__ == "__main__":
    sys.exit(main())
