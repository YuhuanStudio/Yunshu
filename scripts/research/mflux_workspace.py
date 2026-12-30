"""Measure one unserved mflux checkpoint, loaded once, through gpuq --priority -3.

This deliberately calls the native driver without serving/admission: it establishes the
limits admission will use. Reference inputs use the upstream maximum conditioning area
(1024 squared), including for smaller outputs. No network or live server is used.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import tempfile
import time
from pathlib import Path


def measure(
    engine, side: int, references: int, out: Path, reference_side: int | None = None
) -> dict:
    import mlx.core as mx
    import numpy as np
    from PIL import Image, ImageDraw

    from yunshu_engine import mflux_layer
    from yunshu_engine.idle_memory import model_parameter_bytes
    from yunshu_engine.image_engine import picture_steps
    from yunshu_engine.qwen21_image_engine import encode_png

    family = engine._family
    model = family.for_references(engine._model, bool(references))
    source_side = side // 2 if family.operation == "upscale" else reference_side or 1024
    blobs = []
    for i in range(references):
        source = Image.new("RGB", (source_side, source_side), (40 + i * 30, 80, 140))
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
        stream = io.BytesIO()
        source.save(stream, "PNG")
        blobs.append(stream.getvalue())
    arguments = {"seed": 7}
    if family.operation == "upscale":
        arguments |= {"resolution": side, "softness": 0.0}
    else:
        arguments |= {
            "prompt": "a red fox in a green garden, detailed photograph",
            "width": side,
            "height": side,
            "num_inference_steps": family.steps,
        }
    mx.synchronize()
    mx.clear_cache()
    before = mx.get_active_memory()
    weights = model_parameter_bytes(model)
    mx.reset_peak_memory()
    slices = []
    # Adding evals around native VAE calls would change lazy graph lifetimes and
    # the peak being measured. The final driver interval holds the whole decode
    # and image conversion, exactly as the serving engine thread does.
    driver = picture_steps(
        mflux_layer.native_steps(
            model,
            arguments,
            blobs,
            family.reference_argument,
            encoding_method=family.encoding_method,
        )
    )
    try:
        while True:
            start = time.perf_counter()
            try:
                phase = next(driver)
            except StopIteration as finished:
                generated = finished.value
                slices.append(
                    {"phase": "decode_finish", "seconds": time.perf_counter() - start}
                )
                break
            slices.append({"phase": phase, "seconds": time.perf_counter() - start})
    finally:
        driver.close()
    mx.synchronize()
    peak = mx.get_peak_memory()
    image = generated.image
    start = time.perf_counter()
    png = encode_png(image, transparent=False)
    slices[-1]["seconds"] += time.perf_counter() - start
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{side}-{references}.png").write_bytes(png)
    return {
        "side": side,
        "references": references,
        "reference_side": source_side if references else None,
        "weights_bytes": weights,
        "active_before_bytes": before,
        "peak_bytes": peak,
        "workspace_bytes": max(0, peak - before),
        "peak_above_weights_bytes": max(0, peak - weights),
        "slices": slices,
        "checks": {
            "size": image.size == (side, side),
            "nonconstant": float(np.asarray(image).var()) > 0,
        },
        "png_sha256": hashlib.sha256(png).hexdigest(),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--size", required=True, type=int, choices=(512, 1024, 2048))
    parser.add_argument(
        "--references", required=True, help="comma-separated counts, e.g. 0,4"
    )
    parser.add_argument(
        "--reference-sides",
        help="comma-separated reference sizes (Klein only); vary size independently of count/output",
    )
    parser.add_argument("--memory-budget-gb", required=True, type=float)
    parser.add_argument("--artifacts-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    if not os.environ.get("GPUQ_JOB_ID"):
        parser.error("GPU work requires gpuq submit --priority -3")
    counts = [int(value) for value in args.references.split(",")]
    reference_sides = (
        [int(value) for value in args.reference_sides.split(",")]
        if args.reference_sides
        else [None]
    )
    if any(side is not None and (side < 16 or side > 2048) for side in reference_sides):
        parser.error("reference sides must be 16..2048")
    with tempfile.TemporaryDirectory(prefix="yunshu-workspace-home-") as directory:
        os.environ["HOME"] = directory
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
        os.environ["HF_HOME"] = str(Path(directory) / "hf")
        import asyncio

        import mlx.core as mx

        from yunshu_engine.mflux_image_engine import MfluxImageEngine

        # Leave five GB for the process/allocator, as in the queue declaration.
        mx.set_memory_limit(int((args.memory_budget_gb - 5) * 1e9))

        async def run():
            engine = MfluxImageEngine(str(args.model))
            if not engine._family.complete(args.model)[0]:
                raise ValueError("weights must already be complete and local")
            if any(
                not engine._family.minimum_references <= n <= engine._family.references
                for n in counts
            ):
                raise ValueError("references: outside the declared range")
            if args.reference_sides and engine._family.key != "flux2-klein-4b":
                raise ValueError(
                    "reference-sides: only Klein has independent references"
                )
            await engine.start()
            try:
                rows = []
                for reference_side in reference_sides:
                    for count in counts:
                        if not count and reference_side != reference_sides[0]:
                            continue
                        out = args.artifacts_dir
                        if reference_side is not None:
                            out = out / f"references-{reference_side}"
                        row = await asyncio.wrap_future(
                            engine._executor.submit(
                                lambda count=count, out=out, reference_side=reference_side: (
                                    measure(
                                        engine, args.size, count, out, reference_side
                                    )
                                )
                            )
                        )
                        rows.append(row)
                        print(json.dumps(row), flush=True)
                return {
                    "family": engine._family.key,
                    "rows": rows,
                    "probe_sha256": hashlib.sha256(
                        Path(__file__).read_bytes()
                    ).hexdigest(),
                    "complete": all(all(row["checks"].values()) for row in rows),
                }
            finally:
                await engine.stop()

        result = asyncio.run(run())
    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    (args.artifacts_dir / "result.json").write_text(json.dumps(result) + "\n")
    print(json.dumps(result), flush=True)
    return 0 if result["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
