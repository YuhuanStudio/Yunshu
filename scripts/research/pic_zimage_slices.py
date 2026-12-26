"""A Z-Image picture with its denoise steps cut between blocks against the same picture uncut: the pixels, the whole
time and the longest slice (what a chat beside it waits). Needs the GPU: run through gpuq.

    python scripts/research/pic_zimage_slices.py --model DIR --out DIR --size 1024 --size 2048 --size 4096
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from pic_mflux_layer_shots import run_slices

PROMPT = "a red fox sitting in fresh snow, winter forest, photograph"
UNCUT_UP_TO = 2048


def longest(
    slices: list[tuple[str, float]], kinds: tuple[str, ...] | None = None
) -> float:
    """The longest slice in ms; with ``kinds`` only of those ending in one of these names."""
    return max(
        (ms for name, ms in slices if kinds is None or name in kinds), default=0.0
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, action="append", required=True)
    ap.add_argument("--uncut-up-to", type=int, default=UNCUT_UP_TO)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    import mlx.core as mx
    from mflux.models.z_image.variants.z_image import ZImage

    from yunshu_engine import mflux_layer as layer

    model = ZImage(model_path=args.model)
    mx.eval(model.parameters())

    def picture(size: int, cut: bool):
        layer.SLICE_ABOVE_PIXELS = 0 if cut else 1 << 62
        mx.clear_cache()
        mx.reset_peak_memory()
        before = mx.set_cache_limit(2 << 30)
        t0 = time.perf_counter()
        try:
            image, slices = run_slices(
                layer.zimage_steps(
                    model, prompt=PROMPT, seed=11, width=size, height=size, steps=4
                )
            )
        finally:
            mx.set_cache_limit(before)
        name = f"{size}-{'cut' if cut else 'uncut'}"
        image.save(out / f"{name}.png")
        row = {
            "picture": name,
            "s": round(time.perf_counter() - t0, 2),
            "peak_gib": round(mx.get_peak_memory() / 2**30, 2),
            "slices": len(slices),
            "longest_ms": longest(slices),
            "over_1s": [(n, ms) for n, ms in slices if ms > 1000][:8],
            "tail": slices[-12:],
        }
        print("RESULT", row, flush=True)
        return image

    picture(1024, cut=True)  # warm-up
    for size in args.size:
        cut = picture(size, cut=True)
        if size <= args.uncut_up_to:
            same = cut.tobytes() == picture(size, cut=False).tobytes()
            print("RESULT", {"size": size, "same_pixels": same}, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
