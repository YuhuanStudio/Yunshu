"""MS-093: GLM-OCR long-output decode, round driver (generic layer) against the stock mlx-vlm loop on the SAME loaded
weights, greedy, same image and prompt (real model; run through gpuq).

    ocr_decode_gap.py MODEL OUT_DIR

Prints ``RESULT {json}``: tokens / seconds / tokens-per-second of REPS engine calls (wall, prefill included) and of
mlx_vlm.generate (its own prompt_tps / generation_tps), whether the two texts are identical, and the ratio. The probe
only attributes the gap to driver-vs-forward; ``YUNSHU_ROUND_TRACE``-style per-step timing is the follow-up when the ratio is below 1.
"""

from __future__ import annotations

import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

REPS = 3


def make_page(path: Path) -> None:
    import cv2
    import numpy as np

    img = np.full((1400, 1000, 3), 255, dtype=np.uint8)
    for i in range(46):
        line = f"Line {i + 1}: the quick brown fox jumps over {i * 7 + 3} lazy dogs near river bank number {i + 11}."
        cv2.putText(
            img,
            line,
            (10, 28 + i * 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )
    cv2.imwrite(str(path), img)


async def run(model: str, out: Path) -> dict:
    from yunshu_engine import engagement
    from yunshu_engine.ocr_engine import OCREngine

    out.mkdir(parents=True, exist_ok=True)
    page = out / "page.png"
    make_page(page)
    eng = OCREngine(model)
    await eng.start()
    await eng.extract_text(str(page))  # warm (kernels, APC miss)
    runs = []
    for _ in range(REPS):
        t = time.perf_counter()
        r = await eng.extract_text(str(page))
        runs.append(
            (
                time.perf_counter() - t,
                r["completion_tokens"],
                r["prompt_tokens"],
                r["text"],
            )
        )
    res = {
        "engine": {
            "tokens": runs[-1][1],
            "prompt_tokens": runs[-1][2],
            "seconds": [round(x[0], 3) for x in runs],
            "tok_s_wall": round(statistics.median(x[1] / x[0] for x in runs), 1),
        },
        "counters": {k: v["count"] for k, v in engagement.snapshot().items()},
    }
    vlm = eng._vlm
    mdl, proc = vlm._model, vlm._processor
    from mlx_vlm import generate as vlm_generate
    from mlx_vlm.prompt_utils import apply_chat_template

    prompt = apply_chat_template(proc, mdl.config, "Text Recognition:", num_images=1)

    def stock_runs():  # on the engine's MLX thread: the weights' stream belongs to it
        rows = []
        for _ in range(REPS + 1):  # first is the stock path's own warm-up
            t = time.perf_counter()
            g = vlm_generate(
                mdl,
                proc,
                prompt,
                image=[str(page)],
                max_tokens=4096,
                temperature=0.0,
                verbose=False,
            )
            rows.append((time.perf_counter() - t, g))
        return rows

    stock = await asyncio.get_running_loop().run_in_executor(vlm._executor, stock_runs)
    stock = stock[1:]
    res["stock"] = {
        "tokens": stock[-1][1].generation_tokens,
        "seconds": [round(x[0], 3) for x in stock],
        "tok_s_wall": round(
            statistics.median(x[1].generation_tokens / x[0] for x in stock), 1
        ),
        "generation_tps": round(
            statistics.median(x[1].generation_tps for x in stock), 1
        ),
        "prompt_tps": round(statistics.median(x[1].prompt_tps for x in stock), 1),
    }
    res["text_identical"] = stock[-1][1].text.strip() == runs[-1][3].strip()
    res["engine_over_stock_wall"] = round(
        res["engine"]["tok_s_wall"] / res["stock"]["tok_s_wall"], 3
    )
    await eng.stop()
    return res


def main() -> int:
    res = asyncio.run(run(sys.argv[1], Path(sys.argv[2])))
    print("RESULT " + json.dumps(res, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
