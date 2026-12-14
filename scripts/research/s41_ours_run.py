"""SPEC-41: our engine's full pipeline on one fixed request, timed per phase and per denoise step, with the output kept
for parity (mp4 + raw frames / audio). gpuq only.

  gpuq submit --label sonnet-s41-ours --mem-gb 60 --quiet -- python scripts/research/s41_ours_run.py --out DIR \
      --width 512 --height 288 --frames 56 --steps 20 --seed 42 [--dense]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from yunshu_verify import paths as host  # noqa: E402

PROMPT = "A red fox walks through fresh snow in a pine forest, soft morning light, footsteps crunching in the snow."


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(host.H3_AUX))
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--height", type=int, default=288)
    ap.add_argument("--frames", type=int, default=56)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--blocks-per-slice", type=int, default=0)
    ap.add_argument("--solver", default="euler", choices=("euler", "res"))
    ap.add_argument(
        "--turbo", action="store_true", help="Turbo LoRA (steps = evaluations, 4-8)"
    )
    ap.add_argument(
        "--stream", action="store_true", help="SSD block streaming (resident ~2 GB)"
    )
    ap.add_argument(
        "--dense", action="store_true", help="dequantize the trunk to dense bf16 once"
    )
    a = ap.parse_args()

    import os

    from yunshu_engine.h3 import layout, pipeline
    from yunshu_engine.h3.engine import H3VideoEngine

    os.makedirs(a.out, exist_ok=True)
    eng = H3VideoEngine(a.weights)
    eng.dense_trunk = a.dense
    eng.stream_blocks = a.stream
    eng.solver = a.solver
    eng._load_sync()
    req = pipeline.Request(
        a.width,
        a.height,
        layout.validate_request(a.width, a.height, a.frames, a.steps),
        a.steps,
        a.seed,
    )
    stamps: list[tuple[str, float]] = []
    t0 = time.perf_counter()

    def progress(frac: float, phase: str) -> None:
        stamps.append((f"{phase}@{frac:.3f}", time.perf_counter() - t0))

    result: dict = {"keep": True}
    mx.reset_peak_memory()
    gen = eng._steps(
        a.prompt,
        req,
        f"{a.out}/clip.mp4",
        progress,
        a.blocks_per_slice,
        result,
        a.turbo,
    )
    yields = sum(1 for _ in gen)
    total = time.perf_counter() - t0
    np.save(f"{a.out}/frames.npy", result["frames_np"])
    np.save(f"{a.out}/audio.npy", result["audio_np"])
    steps = [t for (n, t) in stamps if n.startswith("denoise")]
    step_s = list(np.diff(steps)) if steps else []
    rec = {
        "impl": "yunshu_engine.h3",
        "args": vars(a),
        "total_s": total,
        "yields": yields,
        "peak_gib": mx.get_peak_memory() / 2**30,
        "phase_marks": stamps
        if len(stamps) < 40
        else [s for s in stamps if not s[0].startswith("denoise")],
        "step_s": step_s,
        "timings": result.get("timings"),
    }
    with open(f"{a.out}/result.json", "w") as fh:
        json.dump(rec, fh, indent=1)
    print(
        json.dumps(
            {k: v for k, v in rec.items() if k not in ("step_s", "phase_marks")},
            indent=1,
        )
    )
    if step_s:
        print("step_s median", float(np.median(step_s)), "first", step_s[0])


if __name__ == "__main__":
    main()
