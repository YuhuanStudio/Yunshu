"""The same large picture decoded in tiles and whole: how far apart they are (seams) and what each needs.

``--size`` 2048 makes both and compares them; larger sizes are only made tiled. Prints per picture the MLX peak and the
longest slice. Needs the GPU: run through gpuq.

    python scripts/research/pic_zimage_tiling.py --model DIR --out DIR --size 2048 [--size 4096]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pic_mflux_layer_shots import run_slices
from PIL import Image, ImageChops

PROMPT = "a red fox sitting in fresh snow, winter forest, photograph"
WHOLE_UP_TO = 2048


def apart(a: Image.Image, b: Image.Image) -> tuple[int, float]:
    """Largest and mean difference per channel."""
    hist = ImageChops.difference(a.convert("RGB"), b.convert("RGB")).histogram()
    total = a.size[0] * a.size[1] * 3
    largest = max(v % 256 for v, n in enumerate(hist) if n)
    return largest, round(sum((v % 256) * n for v, n in enumerate(hist)) / total, 4)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, action="append", required=True)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    import mlx.core as mx
    from mflux.models.z_image.variants.z_image import ZImage

    from yunshu_engine import mflux_layer as layer

    model = ZImage(model_path=args.model)
    mx.eval(model.parameters())

    def picture(size: int, tiled: bool, tag: str = ""):
        layer.TILE_ABOVE_PIXELS = 1024 * 1024 if tiled else 1 << 62
        mx.clear_cache()
        mx.reset_peak_memory()
        before = mx.set_cache_limit(2 << 30)
        try:
            image, slices = run_slices(
                layer.zimage_steps(
                    model, prompt=PROMPT, seed=11, width=size, height=size, steps=4
                )
            )
        finally:
            mx.set_cache_limit(before)
        name = f"{size}-{'tiled' if tiled else 'whole'}{tag}"
        image.save(out / f"{name}.png")
        print(
            "RESULT",
            {
                "picture": name,
                "peak_gib": round(mx.get_peak_memory() / 2**30, 2),
                "active_gib": round(mx.get_active_memory() / 2**30, 2),
                "longest_ms": max(ms for _, ms in slices),
                "last_ms": slices[-1][1],
            },
            flush=True,
        )
        return image

    picture(1024, tiled=False)
    for size in args.size:
        whole = picture(size, tiled=False) if size <= WHOLE_UP_TO else None
        for overlap in (8, 16, 24):
            layer.TILE_OVERLAP = overlap
            tiled = picture(size, tiled=True, tag=f"-o{overlap}")
            if whole is not None:
                print("RESULT", {"size": size, "overlap": overlap, "against_whole": apart(tiled, whole)}, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
