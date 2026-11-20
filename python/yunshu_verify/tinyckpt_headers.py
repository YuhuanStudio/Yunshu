"""Tensor-pattern table of a real checkpoint, read from its safetensors headers only (no MLX).

``python -m yunshu_verify.tinyckpt_headers MODEL_DIR`` prints one line per pattern: the key with the layer, block, shard and expert
indexes folded, the tensor count, the dtype and shape of the first member, and the layer indexes it occurs in. Tiny-checkpoint profiles
are designed from this table.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from yunshu_verify.tinyckpt import read_headers

_FOLDS = (
    (re.compile(r"(^|\.)layers\.\d+\."), r"\1layers.N."),
    (re.compile(r"(^|\.)blocks\.\d+\."), r"\1blocks.N."),
    (re.compile(r"(^|\.)shards\.\d+\."), r"\1shards.*."),
    (re.compile(r"(^|\.)experts\.\d+\."), r"\1experts.*."),
)
_LAYER_INDEX = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def fold(key: str) -> str:
    """A tensor key with its layer, block, shard and expert indexes replaced by placeholders."""
    for pat, repl in _FOLDS:
        key = pat.sub(repl, key)
    return key


def patterns(model_dir: Path) -> list[dict]:
    """One row per folded pattern, sorted by pattern: count, dtype and shape of the first member, and the sorted layer indexes."""
    headers = read_headers(Path(model_dir))
    groups: dict[str, dict] = {}
    for key in sorted(headers):
        dtype, shape = headers[key]
        pat = fold(key)
        row = groups.setdefault(
            pat,
            {
                "pattern": pat,
                "count": 0,
                "dtype": dtype,
                "shape": list(shape),
                "layers": set(),
            },
        )
        row["count"] += 1
        m = _LAYER_INDEX.search(key)
        if m:
            row["layers"].add(int(m.group(1)))
    return [
        {**row, "layers": sorted(row["layers"])} for _, row in sorted(groups.items())
    ]


def _ranges(nums: list[int]) -> str:
    if not nums:
        return "-"
    out: list[str] = []
    start = prev = nums[0]
    for n in nums[1:]:
        if n == prev + 1:
            prev = n
            continue
        out.append(str(start) if start == prev else f"{start}-{prev}")
        start = prev = n
    out.append(str(start) if start == prev else f"{start}-{prev}")
    return ",".join(out)


def render(rows: list[dict]) -> str:
    """One line per pattern: ``pattern xCOUNT DTYPE SHAPE layers=RANGES``."""
    lines = []
    for r in rows:
        shape = "[" + ", ".join(str(d) for d in r["shape"]) + "]"
        lines.append(
            f"{r['pattern']} x{r['count']} {r['dtype']} {shape} layers={_ranges(r['layers'])}"
        )
    return "\n".join(lines) + ("\n" if lines else "")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m yunshu_verify.tinyckpt_headers",
        description=__doc__.splitlines()[0],
    )
    ap.add_argument("model_dir", type=Path)
    args = ap.parse_args(argv)
    sys.stdout.write(render(patterns(args.model_dir)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
