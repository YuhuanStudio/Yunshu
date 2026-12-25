"""Seconds per 1024 px Z-Image-Turbo picture at 4 and 8 steps: Yunshu through its route, or mflux's own class.

One warm-up picture, then three per step count; prints the median and the largest MLX memory and appends one row to
``--out``. Both arms read a 4-bit checkpoint (each in its own layout). Needs the GPU: run through ``gpuq --quiet``.

    python scripts/research/pic_zimage_speed.py --arm yunshu|mflux --model DIR --out FILE [--tag NAME]
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

PROMPT = "a red fox sitting in fresh snow, winter forest, photograph"
STEPS = (4, 8)
REPS = 3
SIZE = 1024


def measure(picture, reps: int = REPS, steps=STEPS) -> dict[str, float]:
    """``{steps: median seconds}`` of ``picture(steps, seed)``, after one warm-up that is not counted."""
    picture(steps[0], 1)
    out = {}
    for n in steps:
        times = []
        for seed in range(11, 11 + reps):
            t0 = time.perf_counter()
            picture(n, seed)
            times.append(time.perf_counter() - t0)
        out[str(n)] = round(statistics.median(times), 2)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("yunshu", "mflux"), required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="")
    args = ap.parse_args(argv)

    import mlx.core as mx

    if args.arm == "yunshu":
        os.environ["YUNSHU_MODEL"] = args.model
        os.environ.setdefault("YUNSHU_AUTH_DISABLED", "true")

        from fastapi.testclient import TestClient

        from yunshu_gateway.main import create_app

        with TestClient(create_app()) as client:

            def picture(n, seed):
                r = client.post(
                    "/v1/images/generations",
                    json={
                        "model": Path(args.model).name,
                        "prompt": PROMPT,
                        "size": f"{SIZE}x{SIZE}",
                        "num_inference_steps": n,
                        "seed": seed,
                    },
                )
                if r.status_code != 200:
                    raise SystemExit(f"{r.status_code} {r.text[:300]}")

            seconds = measure(picture)
    else:
        from mflux.models.z_image.variants.z_image import ZImage

        model = ZImage(model_path=args.model)

        def picture(n, seed):
            image = model.generate_image(
                seed=seed, prompt=PROMPT, num_inference_steps=n, width=SIZE, height=SIZE
            )
            mx.eval(mx.array(0))
            assert image.image.size == (SIZE, SIZE)

        seconds = measure(picture)
    row = {
        "arm": args.arm,
        "tag": args.tag,
        "seconds": seconds,
        "last_peak_gb": round(mx.get_peak_memory() / 1e9, 1),
        "cache_gb": round(mx.get_cache_memory() / 1e9, 1),
    }
    print("RESULT", row, flush=True)
    with open(args.out, "a") as f:
        f.write(json.dumps(row) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
