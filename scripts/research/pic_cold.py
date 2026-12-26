"""What the first picture after a load pays that the second does not: the milliseconds of each slice.

Loads the engine as the server does, then draws the same size twice, after ``--warm`` pixels of a small picture when
given. One process per arm: what is made on first use stays made. Needs the GPU: run through gpuq.

    python scripts/research/pic_cold.py --family z-image|qwen --model DIR [--warm 256] [--no-compile]
"""

from __future__ import annotations

import argparse
import json
import sys
import time


def slices(gen) -> list[tuple[str, int]]:
    """Each slice of ``gen`` named by what it yielded at its end, with its milliseconds."""
    out = []
    while True:
        t0 = time.perf_counter()
        try:
            name = str(next(gen))
        except StopIteration:
            out.append(("last", round((time.perf_counter() - t0) * 1000)))
            return out
        out.append((name, round((time.perf_counter() - t0) * 1000)))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=("z-image", "qwen"), required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--warm", type=int, default=0)
    ap.add_argument("--no-compile", action="store_true")
    args = ap.parse_args(argv)
    import mlx.core as mx

    from yunshu_engine import mflux_layer as layer

    if args.no_compile:
        layer.SLICE_ABOVE_PIXELS = 0
    t0 = time.perf_counter()
    if args.family == "qwen":
        from yunshu_engine.qwen21_image_engine import Qwen21ImageEngine

        engine = Qwen21ImageEngine(args.model)
        engine._load_sync()

        def draw(size: int, steps: int, seed: int):
            return engine._steps(
                prompt="a red fox sitting in fresh snow, photograph",
                width=size,
                height=size,
                num_inference_steps=steps,
                seed=seed,
                references=[],
                transparent=False,
                loras=[],
                extra={},
            )

        steps = 8
    else:
        from yunshu_engine.image_engine import ImageGenEngine

        engine = ImageGenEngine(args.model)
        engine._load_sync()

        def draw(size: int, steps: int, seed: int):
            return layer.zimage_steps(
                engine._model,
                prompt="a red fox sitting in fresh snow, photograph",
                width=size,
                height=size,
                steps=steps,
                seed=seed,
            )

        steps = 4
    row: dict = {
        "family": args.family,
        "warm": args.warm,
        "no_compile": args.no_compile,
    }
    row["load_s"] = round(time.perf_counter() - t0, 2)
    if args.warm:
        t0 = time.perf_counter()
        row["warm_slices"] = slices(draw(args.warm, 2, 1))
        row["warm_s"] = round(time.perf_counter() - t0, 2)
    for number in (1, 2):
        mx.clear_cache()
        t0 = time.perf_counter()
        row[f"picture{number}"] = slices(draw(args.size, steps, 10 + number))
        row[f"picture{number}_s"] = round(time.perf_counter() - t0, 2)
    print("RESULT", json.dumps(row), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
