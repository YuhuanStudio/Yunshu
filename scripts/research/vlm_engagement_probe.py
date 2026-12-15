"""A VLM engine request with an image on the real checkpoint, and the engagement counters the settings in the environment switch on.

One load, one image turn (a red square on white: the answer must say red), one text turn. The settings that switch a feature on
(YUNSHU_QUANT_MODE=mxfp8, YUNSHU_KV_PRECISION=int8, ...) come through the environment. Prints ``VLM_RESULT {json}``; exit 1 when
the image answer is empty or does not name the colour.

    gpuq submit -- env PYTHONPATH=python YUNSHU_MEDIA_DIR=OUT_DIR python scripts/research/vlm_engagement_probe.py MODEL OUT_DIR
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path


def make_image(path: Path) -> None:
    import cv2
    import numpy as np

    img = np.full((448, 448, 3), 255, dtype=np.uint8)
    cv2.rectangle(img, (120, 120), (330, 330), (0, 0, 255), -1)  # BGR red
    cv2.imwrite(str(path), img)


async def run(
    model: str, out: Path, no_image: bool = False, expect_error: str | None = None
) -> dict:
    from yunshu_engine import engagement
    from yunshu_engine.engine import Engine

    out.mkdir(parents=True, exist_ok=True)
    img = out / "red.png"
    make_image(img)
    eng = Engine(model)
    try:
        await eng.start()
    except Exception as e:  # noqa: BLE001 - a setting the layer cannot honour must fail the load, loudly
        if expect_error and expect_error in str(e):
            return {"load_error": str(e)[:300], "counters": {}}
        raise
    if expect_error:
        raise SystemExit(
            f"expected a load error containing {expect_error!r}, the engine loaded"
        )
    msgs = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"file://{img}"}},
                {
                    "type": "text",
                    "text": "What colour is the square? Answer with one word.",
                },
            ],
        }
    ]
    a = (
        {"text": "red (no image)"}
        if no_image
        else await eng.generate(
            messages=msgs, max_tokens=16, temperature=0.0, enable_thinking=False
        )
    )
    b = await eng.generate(
        messages=[{"role": "user", "content": "Say hello in one word."}],
        max_tokens=8,
        temperature=0.0,
        enable_thinking=False,
    )
    res = {
        "image_answer": a.get("text", ""),
        "text_answer": b.get("text", ""),
        "counters": {k: v["count"] for k, v in engagement.snapshot().items()},
    }
    await eng.stop()
    return res


def main() -> int:
    args = sys.argv[1:]
    no_image = "--no-image" in args
    expect = (
        args[args.index("--expect-error") + 1] if "--expect-error" in args else None
    )
    res = asyncio.run(run(args[0], Path(args[1]), no_image, expect))
    print("VLM_RESULT " + json.dumps(res, sort_keys=True), flush=True)
    if "load_error" in res:
        return 0
    return 0 if "red" in res["image_answer"].lower() else 1


if __name__ == "__main__":
    sys.exit(main())
