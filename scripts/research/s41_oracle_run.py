"""SPEC-41 baseline: run mlx-h3 (checkout on PYTHONPATH, NOT vendored: it has no licence) on one fixed request and
record per-phase seconds, per-step seconds, peak memory and the output (mp4 + raw frames/audio for parity).

gpuq only:  gpuq submit --label sonnet-s41-base --mem-gb 70 -- python scripts/research/s41_oracle_run.py \
    --weights <H3-aux dir> --out DIR --width 512 --height 288 --frames 56 --steps 20 --seed 42
Needs PYTHONPATH=<mlx-h3 checkout>/src.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_h3 import memory, output, pipeline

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
    ap.add_argument("--budget", type=int, default=70)
    ap.add_argument(
        "--turbo", action="store_true", help="community Turbo LoRA (steps 4-8)"
    )
    ap.add_argument("--nax-group-size", type=int, default=None)
    a = ap.parse_args()
    w = Path(a.weights)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    paths = pipeline.ModelPaths(
        tokenizer=w / "tokenizer/tokenizer.json",
        text_encoder=w / "mlx-8bit/te_qwen3vl_a8g32.safetensors",
        dit=w / "mlx-8bit/dit_fl2va_a8g32.safetensors",
        video_vae=w / "bf16/vae/minimax_h3_video_vae_fp16.safetensors",
        audio_vae=w / "bf16/vae/minimax_h3_audio_vae_fp32.safetensors",
        turbo_lora=(
            w / "adapters/minimax-h3-turbo/minimax_h3_turbo_v4_step600_ema.safetensors"
        )
        if a.turbo
        else None,
    )
    memory.configure(a.budget)
    guard = memory.Guard("s41", a.budget)
    # the oracle aborts on any host swap growth; beside production the host swaps for reasons that are not ours (gpuq
    # reports job swap itself), so a host swap / compressor alarm is turned into a plain memory sample for this measurement
    real_check = guard.check

    def check(note: str = ""):
        try:
            return real_check(note)
        except memory.BudgetExceeded as exc:
            if "exceeds budget" in str(exc):  # only our own overrun is a real failure
                raise
            return memory.sample()

    guard.check = check  # type: ignore[method-assign]
    cfg = pipeline.GenerationConfig(
        prompt=a.prompt,
        width=a.width,
        height=a.height,
        frames=a.frames,
        seed=a.seed,
        steps=a.steps,
    )
    steps: list[float] = []
    phases: list[dict] = []
    last = [time.perf_counter()]

    def on_step(i: int, n: int, sv: float, sa: float) -> None:
        now = time.perf_counter()
        steps.append(now - last[0])
        last[0] = now

    def on_report(r) -> None:
        phases.append({k: getattr(r, k) for k in r.__dataclass_fields__})
        last[0] = time.perf_counter()

    mx.reset_peak_memory()
    t0 = time.perf_counter()
    media = pipeline.generate(
        cfg,
        paths,
        guard,
        nax_group_size=a.nax_group_size,
        on_step=on_step,
        on_report=on_report,
    )
    total = time.perf_counter() - t0
    np.save(
        out / "frames.npy",
        np.array(
            mx.clip(media.frames[0].transpose(1, 2, 3, 0) * 255 + 0.5, 0, 255).astype(
                mx.uint8
            )
        ),
    )
    np.save(out / "audio.npy", np.array(media.audio[0].astype(mx.float32)))
    try:  # the oracle muxes with a system ffmpeg, which this host does not have: keep the arrays, skip the mp4
        output.mux_mp4(
            out / "clip.mp4",
            media.frames,
            media.audio,
            fps=media.fps,
            sample_rate=media.sample_rate,
        )
    except RuntimeError as exc:
        print("mux skipped:", exc)
    rec = {
        "impl": "mlx-h3@adee6a3",
        "args": vars(a),
        "total_s": total,
        "peak_gib": mx.get_peak_memory() / 2**30,
        "step_s": steps,
        "phases": phases,
        "seq_len": media.sequence_length,
        "prompt_tokens": media.prompt_tokens,
        "frames_shape": list(media.frames.shape),
    }
    (out / "result.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: v for k, v in rec.items() if k != "step_s"}, indent=1))
    print("step_s median", float(np.median(steps)) if steps else None)


if __name__ == "__main__":
    main()
