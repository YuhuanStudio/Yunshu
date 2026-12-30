"""One real checkpoint load, direct mflux / served PNG parity and fixed-seed repeatability.

Run only through gpuq submit --priority -3. Weights must already be local; no download
or server request is made. --check is CPU-only and may be used as gpuq's precheck.
The output records actual MLX peak bytes and pictures for the lead to inspect.
Declare --out <artifacts-dir>/result.json on gpuq itself; pass --artifacts-dir
to this probe so the queue's completion check sees a result file, not a directory.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
import os
import tempfile
import time
from pathlib import Path


def check_local(path: Path) -> None:
    from yunshu_engine.arch.formats.picture_families import family_for_path

    family = family_for_path(path)
    if (
        not path.is_dir()
        or family is None
        or family.driver != "native"
        or not family.complete(path)[0]
    ):
        raise ValueError(f"complete local weights are not present: {path}")


async def verify(engine, out: Path, side: int, steps: int | None) -> dict:
    import mlx.core as mx
    import numpy as np
    from PIL import Image, ImageDraw

    from yunshu_engine.qwen21_image_engine import encode_png

    family = engine._family
    out.mkdir(parents=True, exist_ok=True)
    source_side = side // 2 if family.operation == "upscale" else side
    source = Image.new("RGB", (source_side, source_side), (40, 80, 140))
    draw = ImageDraw.Draw(source)
    draw.ellipse(
        (
            source_side // 4,
            source_side // 4,
            source_side * 3 // 4,
            source_side * 3 // 4,
        ),
        fill=(220, 100, 30),
    )
    buf = io.BytesIO()
    source.save(buf, "PNG")
    (out / "source.png").write_bytes(buf.getvalue())
    references = [buf.getvalue()] if family.minimum_references else []
    prompt = (
        ""
        if family.operation == "upscale"
        else "a red fox in a green garden, detailed photograph"
    )
    kwargs = dict(
        prompt=prompt,
        width=side,
        height=side,
        num_inference_steps=steps,
        seed=7,
        images=references,
        background="transparent" if family.transparency else "opaque",
    )
    args, refs = engine._arguments(
        prompt,
        "",
        side,
        side,
        steps,
        None,
        7,
        {"images": references, "background": kwargs["background"]},
    )
    model = family.for_references(engine._model, bool(refs))

    # Call upstream directly, with only paths for uploaded images. No wrapper callback is
    # needed for the reference output; the server's output below drives the stepped path.
    with tempfile.TemporaryDirectory(prefix="yunshu-picture-reference-") as directory:
        direct_args = dict(args)
        if refs:
            files = []
            for i, blob in enumerate(refs):
                file = Path(directory) / f"reference-{i}.png"
                file.write_bytes(blob)
                files.append(str(file))
            direct_args[family.reference_argument] = (
                files[0] if family.reference_argument == "image_path" else files
            )
        direct = await asyncio.wrap_future(
            engine._executor.submit(lambda: model.generate_image(**direct_args))
        )
    expected = encode_png(direct.image, transparent=family.transparency)
    start = time.monotonic()
    first = await engine.generate_image(**kwargs)
    seconds = time.monotonic() - start
    repeated = await engine.generate_image(**kwargs)
    (out / "direct.png").write_bytes(expected)
    (out / "served.png").write_bytes(first)
    image = Image.open(io.BytesIO(first))
    pixels = np.asarray(image)
    checks = {
        "same_png_as_direct": first == expected,
        "fixed_seed_repeats": first == repeated,
        "size": image.size == (side, side),
        "nonconstant": float(pixels.var()) > 0,
    }
    # An edit additionally exercises the alternate upstream class without reloading Klein.
    if family.references and not family.minimum_references:
        edit = await engine.generate_image(**(kwargs | {"images": [buf.getvalue()]}))
        (out / "edit.png").write_bytes(edit)
        checks["reference_changes_picture"] = edit != first
    if family.transparency:
        checks["rgba"] = image.mode == "RGBA"
    if family.operation == "upscale":
        checks["upscale_2x"] = image.size == tuple(2 * value for value in source.size)
    result = {
        "family": family.key,
        "checks": checks,
        "seconds_uncontrolled": seconds,
        "peak_bytes": mx.get_peak_memory(),
        "png_sha256": hashlib.sha256(first).hexdigest(),
        "probe_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "complete": all(checks.values()),
    }
    # gpuq --expect-complete accepts a complete=true JSON record on one line.
    (out / "result.json").write_text(json.dumps(result) + "\n")
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--artifacts-dir", "--out", dest="out", type=Path)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--quantize", type=int, choices=[4, 8])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if not 64 <= args.size <= 2048 or args.size % 64:
        parser.error("--size must be a multiple of 64 in 64..2048")
    check_local(args.model)
    if args.check:
        return 0
    if not os.environ.get("GPUQ_JOB_ID"):
        raise SystemExit("GPU work requires gpuq submit --priority -3")
    if args.out is None:
        parser.error("--artifacts-dir is required for a real run")
    # Isolate keys, settings and caches before importing any engine code. No paid credentials
    # or live key stores enter the process, including during lifecycle/admission probes.
    with tempfile.TemporaryDirectory(prefix="yunshu-picture-probe-home-") as directory:
        os.environ["HOME"] = directory
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
        os.environ["HF_HOME"] = str(Path(directory) / "hf")
        from yunshu_engine.mflux_image_engine import MfluxImageEngine

        async def run():
            engine = MfluxImageEngine(str(args.model), quantize=args.quantize)
            await engine.start()
            try:
                return await verify(engine, args.out, args.size, args.steps)
            finally:
                await engine.stop()

        result = asyncio.run(run())
    print(json.dumps(result), flush=True)
    return 0 if result["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
