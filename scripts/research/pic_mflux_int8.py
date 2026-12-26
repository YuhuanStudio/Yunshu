"""mflux's Z-Image with MLX's int8 quantized matmul on and off, judged against an fp32 picture of the same seed.

One process per setting (MLX reads ``MLX_ENABLE_INT8_QMM`` once). Each makes the same pictures twice: in mflux's
precision and with ``float32=True`` (the reference), times them, and writes ``<out>/int8<v>-{bf16,fp32}-<seed>.png``.
``--compare`` (no GPU) prints how far every picture is from the fp32 one made with int8 off. Run through gpuq.

    MLX_ENABLE_INT8_QMM=0 python scripts/research/pic_mflux_int8.py --model DIR --out DIR
    python scripts/research/pic_mflux_int8.py --out DIR --compare
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

from PIL import Image, ImageChops

PROMPTS = (
    "a red fox sitting in fresh snow, winter forest, photograph",
    'a shop window with a sign that reads "OPEN DAILY", photograph',
)
SEED = 11
STEPS = 4


def apart(a: Path, b: Path) -> tuple[int, float]:
    """Largest and mean difference per channel of two pictures."""
    x, y = (Image.open(p).convert("RGB") for p in (a, b))
    hist = ImageChops.difference(x, y).histogram()
    total = x.size[0] * x.size[1] * 3
    largest = max(v % 256 for v, n in enumerate(hist) if n)
    return largest, round(sum((v % 256) * n for v, n in enumerate(hist)) / total, 3)


def compare(out: Path) -> dict[str, tuple[int, float]]:
    rows = {}
    for i in range(len(PROMPTS)):
        reference = out / f"int80-fp32-{i}.png"
        for path in sorted(out.glob(f"int8*-{i}.png")):
            rows[path.stem] = apart(reference, path)
    return rows


def run(model_dir: str, out: Path) -> None:
    import mlx.core as mx
    from mflux.models.z_image.variants.z_image import ZImage

    int8 = os.environ.get("MLX_ENABLE_INT8_QMM", "1")
    for name, float32 in (("bf16", False), ("fp32", True)):
        model = ZImage(model_path=model_dir, float32=float32)

        def picture(prompt, model=model):
            return model.generate_image(
                seed=SEED, prompt=prompt, num_inference_steps=STEPS
            )

        picture(PROMPTS[0])  # warm-up
        times = []
        for i, prompt in enumerate(PROMPTS):
            t0 = time.perf_counter()
            generated = picture(prompt)
            times.append(time.perf_counter() - t0)
            generated.image.save(out / f"int8{int8}-{name}-{i}.png")
        print(
            "RESULT",
            {"int8": int8, "precision": name, "s": round(statistics.median(times), 2)},
            flush=True,
        )
        del model
        mx.clear_cache()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--compare", action="store_true")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.compare:
        print(json.dumps(compare(out), indent=1))
    else:
        run(args.model, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
