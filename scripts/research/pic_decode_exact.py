"""The decode in parts against the whole decode on real weights: pixels, MLX peak and seconds.

Draws one picture at ``--size`` and keeps the latents mflux hands to its VAE, then decodes them three ways: whole, in
parts, and in parts with rows cut differently (what arithmetic alone moves). Needs the GPU: run through gpuq.

    python scripts/research/pic_decode_exact.py --family z-image|qwen --model DIR --out DIR
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def differences(a, b) -> dict:
    """Two decodes (values in -1..1) as 8-bit pixels: mean and largest difference, and how many pixels differ."""
    import mlx.core as mx

    def pixels(x):
        return mx.clip(mx.round((x.astype(mx.float32) + 1) * 127.5), 0, 255)

    d = mx.abs(pixels(a) - pixels(b))
    return {
        "mean": round(float(mx.mean(d).item()), 5),
        "max": int(mx.max(d).item()),
        "values_differing": int(mx.sum(d > 0).item()),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=("z-image", "qwen"), required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=2048)
    args = ap.parse_args(argv)
    import mlx.core as mx
    from mflux.models.common.config.model_config import ModelConfig
    from mflux.models.common.vae.block_decoder import VAEBlockDecoder

    from yunshu_engine import mflux_decode

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.family == "qwen":
        from mflux.models.qwen21.variants.edit.qwen_image_21_edit import QwenImage21Edit

        model = QwenImage21Edit(
            quantize=None,
            model_path=args.model,
            model_config=ModelConfig.qwen_image_21_turbo(),
        )
        steps = 8
    else:
        from mflux.models.z_image.variants.z_image import ZImage

        model = ZImage(model_path=args.model, model_config=ModelConfig.z_image_turbo())
        steps = 4
    mx.eval(model.parameters())
    vae = model.vae
    kept = []

    class _Keep:
        def __getattr__(self, name):
            return getattr(vae, name)

        def decode(self, latents):
            mx.eval(latents)
            kept.append(latents)
            return mx.zeros((1, 3, 1, args.size, args.size))

    model.__dict__["vae"] = _Keep()
    model.generate_image(
        seed=11,
        prompt="a red fox sitting in fresh snow, winter forest, photograph",
        num_inference_steps=steps,
        width=args.size,
        height=args.size,
    )
    model.__dict__.pop("vae")
    latents = kept[0]
    if latents is None:
        raise SystemExit("no latents reached the VAE")

    def measured(name, decode):
        mx.clear_cache()
        before = mx.get_active_memory()
        mx.reset_peak_memory()
        t0 = time.monotonic()
        image = decode()
        if image.ndim == 5:
            image = image[:, :, 0]
        mx.eval(image)
        row = {
            "s": round(time.monotonic() - t0, 2),
            "peak_gib": round(mx.get_peak_memory() / 2**30, 2),
            "active_before_gib": round(before / 2**30, 2),
        }
        print("DECODE", name, row, flush=True)
        return image, row

    pauses = []

    def parts():
        return mflux_decode.in_parts(vae, latents, 0.5, lambda: pauses.append(1))

    result: dict = {"family": args.family, "size": args.size}
    # the smaller peaks first: should the whole decode run out of memory, the rest is on record
    mine, result["parts"] = measured("parts", parts)
    result["pauses"] = len(pauses)
    if args.family == "qwen":
        rows = mflux_decode.ROWS
        mflux_decode.ROWS = 80
        other, result["parts_other_rows"] = measured("parts-80-rows", parts)
        mflux_decode.ROWS = rows
    else:
        rows = VAEBlockDecoder.STRIP_ROWS
        VAEBlockDecoder.STRIP_ROWS = 80
        other, result["parts_other_rows"] = measured("parts-80-rows", parts)
        VAEBlockDecoder.STRIP_ROWS = rows
    result["parts_vs_other_rows"] = differences(mine, other)
    print("RESULT", json.dumps(result), flush=True)
    whole, result["whole"] = measured("whole", lambda: vae.decode(latents))
    result["parts_vs_whole"] = differences(mine, whole)
    if args.family == "z-image":
        vae.__dict__["decode_mode"] = VAEBlockDecoder.LEGACY
        plain, result["plain_whole"] = measured(
            "plain-whole", lambda: vae.decode(latents)
        )
        result["parts_vs_plain_whole"] = differences(mine, plain)
        result["whole_vs_plain_whole"] = differences(whole, plain)
    (out / "result.json").write_text(json.dumps(result, indent=1))
    print("RESULT", json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
