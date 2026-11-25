"""Z-Image path identity probe: seeded PNG sha256 of text-to-image, img2img, inpaint and the stream's final frame,
the stream's progress chunks, and a cancel taken after the first step.

    zimage_paths_probe.py --model PATH --out result.json     (PYTHONPATH=<tree>/python)

Run on the base tree and on the candidate tree, then compare the two JSON files for equality.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
import threading


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _mask(w: int, h: int) -> bytes:
    from PIL import Image

    m = Image.new("L", (w, h), 0)
    for x in range(w // 4, 3 * w // 4):
        for y in range(h // 4, 3 * h // 4):
            m.putpixel((x, y), 255)
    out = io.BytesIO()
    m.save(out, "PNG")
    return out.getvalue()


async def run(model: str) -> dict:
    from yunshu_engine.model_manager import ModelType, instantiate_engine

    eng = await instantiate_engine(ModelType.IMAGE_GEN, model, None)
    res: dict = {}
    w = h = 512
    kw = dict(width=w, height=h, num_inference_steps=4, seed=7)
    base = await eng.generate_image("a red apple on a wooden table", **kw)
    res["txt2img"] = sha(base)
    res["img2img"] = sha(
        (await eng.generate("a green apple", image=base, denoise_strength=0.6, **kw))[0]
    )
    res["inpaint"] = sha(
        await eng.inpaint(
            "a blue vase", base, mask=_mask(w, h), denoise_strength=1.0, **kw
        )
    )
    chunks = []
    async for c in eng.generate_image_stream(
        "a red apple on a wooden table", preview_interval=2, **kw
    ):
        chunks.append(
            (
                c["step"],
                c["total_steps"],
                round(c["progress"], 6),
                c["is_final"],
                c["image"] is not None,
            )
        )
        if c["is_final"]:
            res["stream_final"] = sha(c["image"])
    res["stream_chunks"] = chunks
    ev = threading.Event()
    got = []
    async for c in eng.generate_image_stream(
        "a red apple on a wooden table", cancel_event=ev, **kw
    ):
        got.append((c["step"], c["is_final"]))
        ev.set()
    res["cancel_chunks"] = got
    await eng.stop()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import os

    res = asyncio.run(run(os.path.expandvars(a.model)))
    json.dump(res, open(a.out, "w"), indent=1, sort_keys=True)
    print(json.dumps(res, sort_keys=True))


if __name__ == "__main__":
    main()
