"""Z-Image transformer memory / quality A/B (real model).

    zimage_quant_ab.py run --out-dir DIR      # PNGs + result.json (memory, time, per-prompt sha)
    zimage_quant_ab.py compare BEFORE_DIR AFTER_DIR   # PSNR per prompt + memory delta

Run with the main checkout's interpreter and PYTHONPATH=<tree>/python so the old and new trees hit the same fixtures.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import sys
import time

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from yunshu_verify import paths as host  # noqa: E402  (machine paths: one source)

MODEL = host.ZIMAGE_MODEL
PROMPTS = [
    "a red apple on a wooden table, studio light",
    "a lighthouse on a cliff at sunset, oil painting",
    "a small robot reading a book in a library",
    "portrait of an old fisherman, detailed face, 35mm photo",
]


def _mb() -> float:
    import mlx.core as mx

    return round(mx.get_active_memory() / 1e6, 1)


async def _run(out_dir: str) -> dict:
    import mlx.core as mx

    from yunshu_engine.model_manager import ModelType, instantiate_engine

    os.makedirs(out_dir, exist_ok=True)
    res: dict = {"mb_before": _mb()}
    t0 = time.time()
    eng = await instantiate_engine(ModelType.IMAGE_GEN, MODEL, None)
    res["load_s"] = round(time.time() - t0, 1)
    res["mb_loaded"] = _mb()
    mx.reset_peak_memory()
    res["cases"] = []
    for i, p in enumerate(PROMPTS):
        t = time.time()
        png = await eng.generate_image(
            p, width=512, height=512, num_inference_steps=8, seed=11 + i
        )
        dt = time.time() - t
        with open(f"{out_dir}/p{i}.png", "wb") as f:
            f.write(png)
        res["cases"].append(
            {"i": i, "s": round(dt, 2), "sha": hashlib.sha256(png).hexdigest()[:16]}
        )
    res["peak_mb"] = round(mx.get_peak_memory() / 1e6, 1)
    await eng.stop()
    del eng
    import gc

    gc.collect()
    mx.clear_cache()
    res["mb_after_stop"] = _mb()
    with open(f"{out_dir}/result.json", "w") as f:
        json.dump(res, f, indent=1)
    return res


def _psnr(a, b) -> float:
    import numpy as np

    mse = float(np.mean((a.astype("float64") - b.astype("float64")) ** 2))
    return 99.0 if mse == 0 else round(10 * math.log10(255.0**2 / mse), 2)


def cmd_compare(a) -> int:
    import io

    import numpy as np
    from PIL import Image

    rb = json.load(open(f"{a.before}/result.json"))
    ra = json.load(open(f"{a.after}/result.json"))
    print(
        f"memory loaded: {rb['mb_loaded']} -> {ra['mb_loaded']} MB; peak {rb['peak_mb']} -> {ra['peak_mb']} MB; "
        f"load {rb['load_s']}s -> {ra['load_s']}s"
    )
    bad = False
    for i, (cb, ca) in enumerate(zip(rb["cases"], ra["cases"], strict=True)):
        x = np.asarray(Image.open(f"{a.before}/p{i}.png").convert("RGB"))
        y = np.asarray(Image.open(f"{a.after}/p{i}.png").convert("RGB"))
        ps = _psnr(x, y)
        print(
            f"p{i}: PSNR {ps} dB, time {cb['s']}s -> {ca['s']}s, sha {cb['sha']} / {ca['sha']}"
        )
        if ps < 30:
            bad = True
    print("FAILED (PSNR < 30 dB)" if bad else "PASS")
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out-dir", required=True)
    c = sub.add_parser("compare")
    c.add_argument("before")
    c.add_argument("after")
    a = ap.parse_args()
    if a.cmd == "run":
        print(json.dumps(asyncio.run(_run(a.out_dir))))
        return 0
    return cmd_compare(a)


if __name__ == "__main__":
    sys.exit(main())
