"""Bit-equality probe: the row-exact multi-row qmv against the stock one-row call on a checkpoint's real projection shapes.

For every distinct quantized-linear layout (mode, bits, group, N, K) in a checkpoint's safetensors headers, build random
weights of that layout, run ``row_exact_qmv.quantized_linear`` on rows 1..8 and compare each row with
``quantized_matmul`` of that row alone. Layouts the kernel declines are listed (they run the per-row form, exact by
construction). Exit 1 when any supported layout differs. Run through gpuq (it uses Metal).
"""

from __future__ import annotations

import argparse
import json
import re
import struct
import sys
from collections import Counter
from pathlib import Path


def _header(path: Path) -> dict:
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        return json.loads(f.read(n))


def enumerate_layouts(model: Path) -> Counter:
    """Counter of (mode, bits, group, N, K) over the quantized linears of a checkpoint (switch/expert 3-D weights skipped)."""
    cfg = json.loads((model / "config.json").read_text())
    q = cfg.get("quantization") or cfg.get("quantization_config") or {}
    default = (q.get("mode", "affine"), q.get("bits"), q.get("group_size"))
    shapes: dict[str, tuple] = {}
    for shard in sorted(model.glob("*.safetensors")):
        for name, meta in _header(shard).items():
            if name != "__metadata__":
                shapes[name] = tuple(meta["shape"])
    out: Counter = Counter()
    for name, shp in shapes.items():
        if not name.endswith(".scales") or len(shp) != 2:
            continue
        base = name[: -len(".scales")]
        over = q.get(base)
        mode, bits, group = (
            (over.get("mode", "affine"), over["bits"], over["group_size"])
            if isinstance(over, dict)
            else default
        )
        out[(mode, int(bits), int(group), int(shp[0]), int(shp[1]) * int(group))] += 1
    return out


def probe(layouts: Counter, rows_max: int) -> int:
    import mlx.core as mx
    import mlx.nn as nn

    from yunshu_engine.kernels import select
    from yunshu_engine.kernels.omlx import row_exact_qmv

    bad = 0
    for (mode, bits, group, n, k), count in sorted(layouts.items()):
        mx.random.seed(n * 7 + k)
        lin = nn.Linear(k, n, bias=False)
        lin.weight = (mx.random.normal((n, k)) * 0.05).astype(mx.bfloat16)
        ql = nn.QuantizedLinear.from_linear(lin, group_size=group, bits=bits, mode=mode)
        mx.eval(ql.parameters())
        x_all = (mx.random.normal((1, rows_max, k)) * 0.5).astype(mx.bfloat16)
        ok = select.accepts(
            row_exact_qmv._OP,
            "kernel",
            x_all[:, :2].shape,
            x_all.dtype,
            None,
            linear=ql,
        )
        verdict = "declined"
        if ok:
            verdict = "equal"
            for rows in range(1, rows_max + 1):
                x = x_all[:, :rows]
                y = row_exact_qmv.quantized_linear(ql, x)
                for r in range(rows):
                    ref = ql(x[:, r : r + 1])
                    if not bool(mx.array_equal(y[:, r : r + 1], ref).item()):
                        verdict = f"DIFFERS rows={rows} row={r}"
                        break
                if verdict != "equal":
                    break
            if verdict != "equal":
                bad += 1
        print(
            f"{mode:6s} bits={bits} g={group} N={n} K={k} x{count}: {verdict}",
            flush=True,
        )
    print(f"probe done: {len(layouts)} layouts, {bad} differing", flush=True)
    return bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", type=int, default=8)
    a = ap.parse_args()
    layouts = enumerate_layouts(Path(a.model))
    if not layouts:
        print("no quantized layouts found", file=sys.stderr)
        return 2
    return 1 if probe(layouts, a.rows) else 0


if __name__ == "__main__":
    sys.exit(main())
