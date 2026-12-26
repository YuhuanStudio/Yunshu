"""The decode in parts against the whole decode on real VAE weights: pixels, MLX peak and seconds.

Loads the VAE alone. The latents are those of a real picture (``--picture`` through the encoder), kept in a file; each
decode runs in a process of its own and keeps its image in a file, so one decode's memory is never beside another's.
Should the whole decode fail at ``--size``, the difference is measured at ``--fallback`` and only the decode in parts
runs at ``--size``. Needs the GPU: run through gpuq.

    python scripts/research/pic_decode_exact.py --family z-image|qwen --model DIR --picture PNG --out DIR
"""

from __future__ import annotations

import argparse
import json
import subprocess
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


def load_vae(family: str, model: str):
    """The VAE of an mflux-saved checkpoint, nothing else of the model."""
    import mlx.core as mx
    import mlx.nn as nn

    folder = Path(model) / "vae"
    weights: dict = {}
    for shard in sorted(folder.glob("*.safetensors")):
        weights.update(mx.load(str(shard)))
    if family == "qwen":
        from mflux.models.qwen21.model.qwen21_vae.vae import QwenImage21VAE

        vae = QwenImage21VAE(json.loads((folder / "config.json").read_text()))
    else:
        from mflux.models.common.vae.block_decoder import VAEBlockDecoder
        from mflux.models.z_image.model.z_image_vae.vae import VAE

        vae = VAE()
        vae.decode_mode = VAEBlockDecoder.LOW_MEMORY  # as mflux's initializer
    if any(name.endswith(".scales") for name in weights):
        nn.quantize(vae, bits=8, class_predicate=lambda p, _m: f"{p}.scales" in weights)
    vae.load_weights(list(weights.items()), strict=True)
    mx.eval(vae.parameters())
    return vae


def stage(args) -> int:
    import mlx.core as mx
    import numpy as np
    from PIL import Image

    from yunshu_engine import mflux_decode

    vae = load_vae(args.family, args.model)
    latents_file = Path(args.out) / f"latents-{args.size}.safetensors"
    if args.stage == "latents":
        picture = Image.open(args.picture).convert("RGB")
        picture = picture.resize((args.size, args.size), Image.Resampling.LANCZOS)
        x = mx.array(np.asarray(picture).astype(np.float32) / 127.5 - 1)
        x = x.transpose(2, 0, 1)[None]
        if args.family == "qwen":  # four channels in: the picture is opaque
            x = mx.concatenate([x, mx.ones_like(x[:, :1])], axis=1)
        latents = vae.encode(x.astype(mx.bfloat16))
        mx.eval(latents)
        mx.save_safetensors(str(latents_file), {"latents": latents})
        print("LATENTS", latents.shape, mx.get_peak_memory() / 2**30, flush=True)
        return 0
    latents = mx.load(str(latents_file))["latents"]
    pauses: list[int] = []
    if args.stage == "parts-80-rows":
        if args.family == "qwen":
            mflux_decode.ROWS = 80
        else:
            from mflux.models.common.vae.block_decoder import VAEBlockDecoder

            VAEBlockDecoder.STRIP_ROWS = 80
    if args.stage == "plain-whole":
        from mflux.models.common.vae.block_decoder import VAEBlockDecoder

        vae.decode_mode = VAEBlockDecoder.LEGACY
    mx.clear_cache()
    before = mx.get_active_memory()
    mx.reset_peak_memory()
    t0 = time.monotonic()
    if args.stage.startswith("parts"):
        image = mflux_decode.in_parts(vae, latents, 0.5, lambda: pauses.append(1))
    else:
        image = vae.decode(latents)
    if image.ndim == 5:
        image = image[:, :, 0]
    mx.eval(image)
    row = {
        "s": round(time.monotonic() - t0, 2),
        "peak_gib": round(mx.get_peak_memory() / 2**30, 2),
        "weights_gib": round(before / 2**30, 2),
        "pauses": len(pauses),
    }
    mx.save_safetensors(
        str(Path(args.out) / f"{args.stage}-{args.size}.safetensors"),
        {"image": image.astype(mx.float32)[:, :3]},
    )
    print("ROW", json.dumps(row), flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=("z-image", "qwen"), required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--picture", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=2048)
    ap.add_argument("--fallback", type=int, default=1536)
    ap.add_argument("--stage")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.stage:
        return stage(args)

    def run(name: str, size: int) -> dict | None:
        cmd = [sys.executable, __file__, "--family", args.family, "--model", args.model]
        cmd += ["--picture", args.picture, "--out", args.out]
        cmd += ["--stage", name, "--size", str(size)]
        done = subprocess.run(cmd, capture_output=True, text=True)
        rows = [r for r in done.stdout.splitlines() if r.startswith(("ROW", "LATENTS"))]
        print(name, size, done.returncode, rows, done.stderr[-500:], flush=True)
        if done.returncode:
            return None
        return json.loads(rows[-1][4:]) if rows[-1].startswith("ROW ") else {}

    def compare(a: str, b: str, size: int) -> dict:
        import mlx.core as mx

        mx.set_default_device(mx.cpu)

        def load(n):
            return mx.load(str(out / f"{n}-{size}.safetensors"))["image"]

        return differences(load(a), load(b))

    result: dict = {"family": args.family, "size": args.size}
    names = ["parts", "parts-80-rows", "whole"]
    if args.family == "z-image":
        names.append("plain-whole")
    size = args.size
    if run("latents", size) is None:
        raise SystemExit("the latents could not be made")
    for name in ("parts", "parts-80-rows"):
        result[f"{name}_{size}"] = run(name, size)
    if result[f"parts_{size}"] is None:
        raise SystemExit("the decode in parts failed")
    compared = size
    result[f"whole_{size}"] = run("whole", size)
    if result[f"whole_{size}"] is None:
        compared = args.fallback
        if run("latents", compared) is None:
            raise SystemExit("the latents could not be made")
        for name in names[:3]:
            result[f"{name}_{compared}"] = run(name, compared)
    result["compared_at"] = compared
    result["parts_vs_other_rows"] = compare("parts", "parts-80-rows", compared)
    result["parts_vs_whole"] = compare("parts", "whole", compared)
    if args.family == "z-image" and run("plain-whole", compared) is not None:
        result["parts_vs_plain_whole"] = compare("parts", "plain-whole", compared)
        result["whole_vs_plain_whole"] = compare("whole", "plain-whole", compared)
    (out / "result.json").write_text(json.dumps(result, indent=1))
    print("RESULT", json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
