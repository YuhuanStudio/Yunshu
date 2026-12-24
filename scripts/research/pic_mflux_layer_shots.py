"""The first real Z-Image pictures through ``yunshu_engine.mflux_layer``: one per feature, with the time of every slice.

text, mflux's own call (must be the same pixels), picture to picture at two strengths, a mask, a LoRA on and off,
ControlNet with a line drawing. Writes PNGs and ``shots.json`` (per shot: seconds, the longest slice in ms, the
slices). Needs the GPU: run through gpuq.

    python scripts/research/pic_mflux_layer_shots.py --model MFLUX_DIR --lora FILE --controlnet FILE --out DIR
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw

SIZE = 1024
STEPS = 8
SEED = 11
FOX = "a red fox sitting in fresh snow, winter forest, photograph"
ROOM = "a bright living room with a sofa by the window, photograph"
HOUSE = "a wooden cabin with a tree beside it, golden evening light, photograph"


def run_slices(gen) -> tuple[object, list[tuple[str, float]]]:
    """Advance ``gen`` to its end; returns its value and each slice's name and milliseconds."""
    slices = []
    name = "start"
    while True:
        t0 = time.perf_counter()
        try:
            name = str(next(gen))
        except StopIteration as stop:
            slices.append(("last", round((time.perf_counter() - t0) * 1000, 1)))
            return stop.value, slices
        slices.append((name, round((time.perf_counter() - t0) * 1000, 1)))


def lines(size: int) -> Image.Image:
    im = Image.new("RGB", (size, size), "black")
    d = ImageDraw.Draw(im)
    u = size / 16
    for shape in (
        [(3, 8), (3, 14), (10, 14), (10, 8), (3, 8)],
        [(2, 8), (6.5, 3.5), (11, 8), (2, 8)],
        [(5, 14), (5, 10.5), (7, 10.5), (7, 14)],
        [(13, 14), (13, 10)],
    ):
        d.line([(x * u, y * u) for x, y in shape], fill="white", width=6)
    d.ellipse([7.8 * u, 9 * u, 9.2 * u, 10.4 * u], outline="white", width=6)
    d.ellipse([11.5 * u, 6 * u, 14.5 * u, 10 * u], outline="white", width=6)
    return im


def hole(size: int) -> Image.Image:
    """L mask, 255 (paint anew) in a lower right ellipse."""
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).ellipse(
        [size * 0.58, size * 0.58, size * 0.92, size * 0.92], fill=255
    )
    return mask


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    for flag in ("--model", "--lora", "--controlnet", "--out"):
        ap.add_argument(flag, required=True)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    import mlx.core as mx
    from mflux.models.z_image.variants.z_image import ZImage

    from yunshu_engine import mflux_layer as layer

    t0 = time.perf_counter()
    model = ZImage(model_path=args.model)
    mx.eval(model.parameters())
    rows: list[dict] = [{"shot": "load", "s": round(time.perf_counter() - t0, 2)}]
    print(rows[0], flush=True)

    def shot(name, gen):
        start = time.perf_counter()
        picture, slices = run_slices(gen)
        picture.save(out / f"{name}.png")
        row = {
            "shot": name,
            "s": round(time.perf_counter() - start, 2),
            "longest_ms": max(ms for _, ms in slices),
            "slices": slices,
            "peak_gb": round(mx.get_peak_memory() / 1e9, 1),
        }
        rows.append(row)
        print({k: v for k, v in row.items() if k != "slices"}, flush=True)
        (out / "shots.json").write_text(json.dumps(rows, indent=1))
        mx.clear_cache()
        return picture

    def z(**kw):
        return layer.zimage_steps(
            model, seed=SEED, width=SIZE, height=SIZE, steps=STEPS, **kw
        )

    shot("0-warmup", z(prompt=FOX))
    base = shot("1-text", z(prompt=FOX))
    own = model.generate_image(
        seed=SEED, prompt=FOX, num_inference_steps=STEPS, width=SIZE, height=SIZE
    ).image
    same = own.convert("RGB").tobytes() == base.convert("RGB").tobytes()
    rows.append({"shot": "1-own", "same_pixels_as_mflux": same})
    shot(
        "2-img2img-0.6",
        z(prompt="a watercolor painting of a fox in snow", source=base, strength=0.6),
    )
    shot(
        "2-img2img-0.95",
        z(prompt="a watercolor painting of a fox in snow", source=base, strength=0.95),
    )
    shot(
        "3-mask",
        z(
            prompt="a large blue ball lying in the snow, photograph",
            source=base,
            mask=hole(SIZE),
        ),
    )
    off = shot("5-lora-off", z(prompt=ROOM))
    shot("5-lora-on", z(prompt=ROOM, adapters=[(args.lora, 1.0)]))
    again = shot("7-lora-off-again", z(prompt=ROOM))
    controlled = layer.zimage_controlnet(model, args.controlnet)
    mx.eval(controlled.controlnet.parameters())
    shot(
        "4-controlnet",
        layer.zimage_control_steps(
            controlled,
            prompt=HOUSE,
            control=lines(SIZE),
            scale=0.9,
            seed=SEED,
            width=SIZE,
            height=SIZE,
            steps=STEPS,
        ),
    )
    ok = same and off.tobytes() == again.tobytes()
    rows.append(
        {
            "same_as_mflux": same,
            "lora_off_again_identical": off.tobytes() == again.tobytes(),
        }
    )
    (out / "shots.json").write_text(json.dumps(rows, indent=1))
    print("RESULT", rows[-1], flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
