"""M6: a ~15 s machine-state canary run before and after a timing stage.

A fixed bf16 matmul (compute) and a fixed streaming copy (memory bandwidth) are timed on the GPU; two samples of the same machine differ by
well under ``BAND_PCT`` when it is quiet. A timing result whose canary drifted more than that between its start and end ran on a machine whose
speed changed (thermal state, another process, memory pressure), so it is INCONCLUSIVE instead of a verdict. ``drift`` / ``in_band`` are pure
and unit-tested; ``measure`` is the GPU job (``python -m yunshu_verify.canary --out FILE``, always through gpuq).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

BAND_PCT = 6.0  # two canaries of one quiet machine agree within this: 10 runs on the M5 (reps 15 and 60) spread 2.5-5.5 % max-min (copy_gbps worst)
METRICS = ("matmul_ms", "copy_gbps")
N = 4096
COPY_ELEMS = 256 * 1024 * 1024  # 512 MB of bf16 read and written per pass


def drift(
    before: dict, after: dict, metrics: tuple[str, ...] = METRICS
) -> dict[str, float]:
    """Percent change of each metric from ``before`` to ``after`` (a missing or non-positive value raises: no canary, no verdict)."""
    out = {}
    for m in metrics:
        b, a = before.get(m), after.get(m)
        if not b or not a or b <= 0 or a <= 0:
            raise ValueError(
                f"canary metric {m} missing or non-positive (before={b}, after={a})"
            )
        out[m] = (a / b - 1.0) * 100.0
    return out


def in_band(
    before: dict | None, after: dict | None, band_pct: float = BAND_PCT
) -> tuple[bool, str]:
    """(ok, why): a missing canary is not in band (fail closed)."""
    if not before or not after:
        return False, "no canary sample before or after the timing stage"
    try:
        d = drift(before, after)
    except ValueError as exc:
        return False, str(exc)
    worst = max(d.values(), key=abs)
    if abs(worst) > band_pct:
        return False, "machine speed drifted during the timing stage: " + ", ".join(
            f"{k} {v:+.1f} %" for k, v in d.items()
        ) + f" (band {band_pct:g} %)"
    return True, ", ".join(f"{k} {v:+.1f} %" for k, v in d.items())


def measure(reps: int = 60, warm: int = 5) -> dict:
    """The GPU part: median matmul time and streaming-copy bandwidth over ``reps`` passes (MLX imported here only)."""
    import mlx.core as mx

    a = mx.random.normal((N, N)).astype(mx.bfloat16)
    b = mx.random.normal((N, N)).astype(mx.bfloat16)
    src = mx.ones((COPY_ELEMS,), dtype=mx.bfloat16)
    mx.eval(a, b, src)
    mm, cp = [], []
    for i in range(warm + reps):
        t = time.perf_counter()
        mx.eval(a @ b)
        t_mm = (time.perf_counter() - t) * 1e3
        t = time.perf_counter()
        mx.eval(src * 2)
        t_cp = time.perf_counter() - t
        if i >= warm:
            mm.append(t_mm)
            cp.append(2 * COPY_ELEMS * 2 / t_cp / 1e9)
    return {
        "matmul_ms": round(statistics.median(mm), 4),
        "copy_gbps": round(statistics.median(cp), 2),
        "reps": reps,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    res = measure()
    print(json.dumps(res), flush=True)
    a.out.write_text(
        json.dumps({"t": "canary", **res})
        + "\n"
        + json.dumps({"t": "complete", "complete": True})
        + "\n"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
