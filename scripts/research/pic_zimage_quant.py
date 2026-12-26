"""Quantized Z-Image-Turbo copies against the bf16 original, both through mflux.

``--save BITS`` loads ``--model`` (the original), quantizes it with mflux and writes it to ``--to``. Without it,
``--model`` makes one picture per prompt into ``--out`` as ``<name>-<i>.png``. ``--compare`` (no GPU) prints how far
every name's pictures are from the ``bf16`` ones. The model arms need the GPU: run through gpuq.

    python scripts/research/pic_zimage_quant.py --model DIR --save 8 --to DIR
    python scripts/research/pic_zimage_quant.py --model DIR --name q8 --out DIR
    python scripts/research/pic_zimage_quant.py --out DIR --compare
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pic_mflux_int8 import apart

PROMPTS = (
    "a red fox sitting in fresh snow, winter forest, photograph",
    'a shop window with a sign that reads "OPEN DAILY", photograph',
    "一家麵館的招牌寫著「牛肉麵」，夜晚的街道，照片",
    "close-up portrait of an old fisherman, weathered skin, soft light, photograph",
    "a watercolor painting of a lighthouse on a cliff",
    "an isometric illustration of a small kitchen, flat colours",
)
SEED = 11
STEPS = 8
REFERENCE = "bf16"


def compare(out: Path) -> dict[str, dict]:
    """Per copy, the mean difference from the original's picture for every prompt, and their average."""
    names = sorted(
        {p.stem.rsplit("-", 1)[0] for p in out.glob("*-*.png")} - {REFERENCE}
    )
    rows = {}
    for name in names:
        means = [
            apart(out / f"{REFERENCE}-{i}.png", out / f"{name}-{i}.png")[1]
            for i in range(len(PROMPTS))
        ]
        rows[name] = {"per_prompt": means, "mean": round(sum(means) / len(means), 3)}
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--save", type=int, choices=(4, 8))
    ap.add_argument("--to")
    ap.add_argument("--name")
    ap.add_argument("--out")
    ap.add_argument("--compare", action="store_true")
    args = ap.parse_args(argv)
    if args.compare:
        print(json.dumps(compare(Path(args.out)), indent=1))
        return 0

    from mflux.models.z_image.variants.z_image import ZImage

    if args.save:
        ZImage(quantize=args.save, model_path=args.model).save_model(args.to)
        print("RESULT saved", args.to, flush=True)
        return 0
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = ZImage(model_path=args.model)
    for i, prompt in enumerate(PROMPTS):
        image = model.generate_image(
            seed=SEED, prompt=prompt, num_inference_steps=STEPS
        )
        image.image.save(out / f"{args.name}-{i}.png")
        print("RESULT", args.name, i, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
