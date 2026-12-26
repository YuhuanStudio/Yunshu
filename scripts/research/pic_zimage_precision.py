"""Where the time of a Z-Image step goes: the precision the transformer runs in, and compilation.

mflux makes the same picture in about half our time. Suspect: the timestep embedding and the text features are
float32, so every activation of the transformer is promoted to float32. Arms, each 4 steps at 1024 px with one seed:
``as-is``; ``bf16`` (embedding, text features, rotary table and pad tokens in bfloat16, weights untouched); ``bf16-all``
(the float parameters too, quantization scales included). Prints the output dtype, seconds (median of 3) and how far
each picture is from ``as-is``. Needs the GPU: run through ``gpuq --quiet``.

    python scripts/research/pic_zimage_precision.py --model DIR --out DIR
"""

from __future__ import annotations

import argparse
import asyncio
import io
import statistics
import sys
import time
from pathlib import Path

from PIL import Image, ImageChops

PROMPT = "a red fox sitting in fresh snow, winter forest, photograph"
ARMS = ("as-is", "bf16", "bf16-all")


def apart(a: bytes, b: bytes) -> tuple[int, float]:
    """Largest and mean difference per channel of two pictures."""
    x, y = (Image.open(io.BytesIO(p)).convert("RGB") for p in (a, b))
    hist = ImageChops.difference(x, y).histogram()
    total = x.size[0] * x.size[1] * 3
    largest = max(v % 256 for v, n in enumerate(hist) if n)
    return largest, round(sum((v % 256) * n for v, n in enumerate(hist)) / total, 3)


def cast_engine(engine, arm: str) -> None:
    """Change the loaded engine in place for ``arm`` (arms are applied in the order of ``ARMS``)."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_map

    tr = engine._transformer
    if arm == "bf16":

        class Cast(nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner

            def __call__(self, *a):
                return tree_map(lambda v: v.astype(mx.bfloat16), self.inner(*a))

        tr.t_embedder = Cast(tr.t_embedder)
        tr.rope_embedder = Cast(tr.rope_embedder)
        tr.x_pad_token = tr.x_pad_token.astype(mx.bfloat16)
        tr.cap_pad_token = tr.cap_pad_token.astype(mx.bfloat16)
        encode = engine._encode_prompt
        engine._encode_prompt = lambda p: encode(p).astype(mx.bfloat16)
    elif arm == "bf16-all":
        tr.update(
            tree_map(
                lambda v: (
                    v.astype(mx.bfloat16) if mx.issubdtype(v.dtype, mx.floating) else v
                ),
                tr.parameters(),
            )
        )
        mx.eval(tr.parameters())


async def run(args) -> int:
    import mlx.core as mx

    from yunshu_engine.image_engine import ImageGenEngine

    engine = ImageGenEngine(args.model)
    await engine.start()
    seen: list[str] = []
    forward = type(engine._transformer).__call__

    def watched(self, *a, **kw):
        out = forward(self, *a, **kw)
        seen[:] = [str(out.dtype)]
        return out

    type(engine._transformer).__call__ = watched
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    first = b""
    for arm in ARMS:
        cast_engine(engine, arm)
        await engine.generate_image(PROMPT, num_inference_steps=4, seed=1)
        times = []
        for _ in range(3):
            t0 = time.perf_counter()
            png = await engine.generate_image(PROMPT, num_inference_steps=4, seed=11)
            times.append(time.perf_counter() - t0)
        first = first or png
        (out / f"{arm}.png").write_bytes(png)
        row = {
            "arm": arm,
            "output": seen[0],
            "s": round(statistics.median(times), 2),
            "max_mean_diff": apart(first, png),
            "peak_gb": round(mx.get_peak_memory() / 1e9, 1),
        }
        print("RESULT", row, flush=True)
    await engine.stop()
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    return asyncio.run(run(ap.parse_args(argv)))


if __name__ == "__main__":
    sys.exit(main())
