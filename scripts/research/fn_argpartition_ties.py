"""Which blocks does the GPU argpartition keep when scores tie at the top-k cutoff?

The QSA indexer picks ``mx.argpartition(scores, kth=-512)[..., -512:]`` of [B, T, N] fp32 scores. This probe feeds
adversarial tie patterns and compares the chosen SET with two deterministic rules (ties to the lower index, ties to
the higher index) and, when neither matches, reports how the chosen tied indices look. Run through gpuq.
"""

from __future__ import annotations

import json
import sys

import mlx.core as mx
import numpy as np

TOPK = 512


def chosen(scores: np.ndarray) -> list[set]:
    out = mx.argpartition(mx.array(scores), kth=-TOPK, axis=-1)[..., -TOPK:]
    mx.eval(out)
    o = np.array(out)
    return [set(map(int, row)) for row in o.reshape(-1, TOPK)]


def rule(scores: np.ndarray, lower_wins: bool) -> list[set]:
    sets = []
    for row in scores.reshape(-1, scores.shape[-1]):
        idx = np.arange(len(row))
        key = idx if lower_wins else -idx
        order = np.lexsort((key, -row))  # value desc, then index asc (or desc)
        sets.append(set(map(int, order[:TOPK])))
    return sets


def cases(rng: np.random.Generator):
    for n in (600, 2051, 8200, 32768):
        base = rng.normal(size=(1, 2, n)).astype(np.float32)
        yield f"distinct n={n}", base
        yield f"all-equal n={n}", np.ones((1, 2, n), np.float32)
        yield f"zeros n={n}", np.zeros((1, 2, n), np.float32)
        small = rng.integers(0, 4, size=(1, 2, n)).astype(np.float32)
        yield f"int0-3 n={n}", small
        x = np.full((1, 2, n), -1.0, np.float32)
        x[..., :300] = 5.0 + rng.random((1, 2, 300))  # 300 clear winners
        x[..., 300 : 300 + 900] = 2.0  # 900-way tie straddling the cutoff
        yield f"cutoff-tie n={n}", x
        y = x.copy()
        y[..., 5] = -np.inf
        y[..., n - 40 :] = -np.inf  # invalid tail blocks
        yield f"cutoff-tie+inf n={n}", y
        z = rng.normal(size=(1, 2, n)).astype(np.float32)
        z[..., rng.permutation(n)[: n // 2]] = 0.5  # half the blocks tie at 0.5
        yield f"half-tie n={n}", z


def main() -> int:
    rng = np.random.default_rng(7)
    rows = []
    for name, sc in cases(rng):
        got = chosen(sc)
        lo, hi = rule(sc, True), rule(sc, False)
        ok_lo = all(g == r for g, r in zip(got, lo, strict=True))
        ok_hi = all(g == r for g, r in zip(got, hi, strict=True))
        rows.append(
            {"case": name, "lower_index_wins": ok_lo, "higher_index_wins": ok_hi}
        )
        print(json.dumps(rows[-1]), flush=True)
    print(
        "complete",
        json.dumps(
            {
                "all_lower": all(r["lower_index_wins"] for r in rows),
                "all_higher": all(r["higher_index_wins"] for r in rows),
            }
        ),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
