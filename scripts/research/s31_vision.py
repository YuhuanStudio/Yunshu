"""SPEC-31: Apple Vision OCR on the S28 screenshot set: which compute units Vision lists, latency and CER, default vs usesCPUOnly.

Run through gpuq (Vision runs on the OS ML stack). Fails closed: a helper that does not build or start is a nonzero exit.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "python"))

import s28_coexist as sc  # noqa: E402

from yunshu_engine import vision_ocr  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=8)
    a = ap.parse_args()
    out = Path(a.out)

    def emit(rec):
        with out.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)

    cache = Path(a.cache)
    emit({"stage": "devices", **vision_ocr.describe_devices(cache)})
    with tempfile.TemporaryDirectory() as td:
        shot = Path(td) / "screenshot.png"
        text = sc.make_screenshot(shot)
        for name, cpu in (("default", False), ("cpu_only", True)):
            v = vision_ocr.VisionOcr(cpu_only=cpu, cache=cache)
            try:
                v.recognize(str(shot))  # warm
                ms, cers = [], []
                for _ in range(a.reps):
                    t, got = v.recognize(str(shot))
                    ms.append(t)
                    cers.append(sc.cer(text, got))
            finally:
                v.close()
            emit(
                {
                    "stage": "ocr",
                    "mode": name,
                    "reps": a.reps,
                    "recognize_ms_p50": round(statistics.median(ms), 1),
                    "recognize_ms_max": round(max(ms), 1),
                    "cer_mean": round(statistics.mean(cers), 5),
                    "chars": len(text),
                }
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
