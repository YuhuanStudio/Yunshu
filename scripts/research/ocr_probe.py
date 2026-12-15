"""OCR on the real GLM-OCR checkpoint: a text-heavy page, a full extraction, the same page cancelled mid-generation, and the engine counters.

OCREngine generates through Engine.generate (a round-driver row); a client disconnect sets ``cancel_event`` and the row must stop
between decode steps instead of running to the 4096-token cap. Prints ``OCR_RESULT {json}``; exit 1 when the cancelled call is not
shorter than the full one or returns late.

    gpuq submit -- env PYTHONPATH=python python scripts/research/ocr_probe.py MODEL OUT_DIR [--cancel-after 1.5]
"""

from __future__ import annotations

import asyncio
import json
import sys
import threading
import time
from pathlib import Path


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


async def run(model: str, out: Path, cancel_after: float) -> dict:
    from yunshu_engine import engagement
    from yunshu_engine.ocr_engine import OCREngine

    out.mkdir(parents=True, exist_ok=True)
    page = out / "page.png"
    make_page(page)
    eng = OCREngine(model)
    await eng.start()

    def timed_call(**kw):
        async def go():
            t = time.perf_counter()
            r = await eng.extract_text(str(page), **kw)
            return r, time.perf_counter() - t

        return go()

    full, t_full = await timed_call()
    again, t_again = await timed_call()  # a hit on the first call's prefix

    ev = threading.Event()
    timer = threading.Timer(cancel_after, ev.set)
    timer.start()
    cut, t_cut = await timed_call(cancel_event=ev)
    timer.cancel()
    after_cut, t_after = await timed_call()  # the call after a cancelled one

    def first_diff(a: str, b: str) -> int:
        return next(
            (i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y),
            min(len(a), len(b)),
        )

    res = {
        "full": {
            "seconds": round(t_full, 2),
            "completion_tokens": full["completion_tokens"],
            "chars": len(full["text"]),
        },
        "repeat": {
            "seconds": round(t_again, 2),
            "completion_tokens": again["completion_tokens"],
            "same_text": again["text"] == full["text"],
            "first_diff": first_diff(again["text"], full["text"]),
            "prompt_tokens": again["prompt_tokens"],
        },
        "cancelled": {
            "after_s": cancel_after,
            "seconds": round(t_cut, 2),
            "completion_tokens": cut["completion_tokens"],
            "chars": len(cut["text"]),
        },
        "after_cancel": {
            "seconds": round(t_after, 2),
            "completion_tokens": after_cut["completion_tokens"],
            "same_text": after_cut["text"] == full["text"],
            "first_diff": first_diff(after_cut["text"], full["text"]),
        },
        "counters": {k: v["count"] for k, v in engagement.snapshot().items()},
    }
    await eng.stop()
    return res


def main() -> int:
    cancel_after = 1.5
    if "--cancel-after" in sys.argv:
        cancel_after = float(sys.argv[sys.argv.index("--cancel-after") + 1])
    res = asyncio.run(run(sys.argv[1], Path(sys.argv[2]), cancel_after))
    print("OCR_RESULT " + json.dumps(res, sort_keys=True), flush=True)
    ok = (
        res["cancelled"]["completion_tokens"] < res["full"]["completion_tokens"]
        and res["cancelled"]["seconds"] < cancel_after + 5.0
        and res["repeat"]["same_text"]
        and res["after_cancel"]["same_text"]
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
