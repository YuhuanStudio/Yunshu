"""ATD chunk latency beside a decoding text model on one MLX thread (fish-realtime plan section 8.1).

One thread alternates between decode steps of a text model and ATD chunk steps, like the engine's single MLX
thread does: an ATD chunk becomes due every 320 ms of wall time and waits for the decode step in flight.
Reports ATD latency (due -> done) p50/p99, and decode tok/s with and without ATD. Exits nonzero on failure.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


def run_schedule(decode_step, atd_step, *, seconds, period_s, clock=time.perf_counter):
    """Run decode steps back to back; call ``atd_step(index)`` each time a 320 ms chunk is due.

    Returns ``(latencies_ms, decode_steps, elapsed_s)``; the latency of a chunk is the time from the moment it
    was due until its step returned, so it includes waiting for a decode step in flight and for earlier chunks.
    """
    start = clock()
    latencies: list[float] = []
    steps = 0
    index = 0
    while True:
        now = clock()
        if now - start >= seconds:
            break
        due = start + index * period_s
        if atd_step is not None and now >= due:
            atd_step(index)
            latencies.append((clock() - due) * 1000)
            index += 1
            continue
        decode_step()
        steps += 1
    return latencies, steps, clock() - start


def summarize(latencies, skip):
    arr = np.asarray(latencies[skip:], dtype=np.float64)
    if arr.size == 0:
        raise ValueError("no latency samples after warm-up skip")
    return {
        "n": int(arr.size),
        "p50_ms": float(np.percentile(arr, 50)),
        "p99_ms": float(np.percentile(arr, 99)),
        "max_ms": float(arr.max()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("text_model", type=Path)
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--skip", type=int, default=6)
    args = parser.parse_args()

    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache

    from yunshu_engine.turn_detect.audio_mel import MelCalibration
    from yunshu_engine.turn_detect.detector import TurnDetector
    from yunshu_engine.turn_detect.loader import load_checkpoint

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "realmodel"))
    from check_fish_atd import read_pcm

    weights, metadata = load_checkpoint(args.checkpoint)
    calibration = MelCalibration.load(args.checkpoint / "mel_calibration.json")
    detector = TurnDetector(weights, metadata, calibration)
    pcm = read_pcm(args.fixtures / "sample_multiturn.wav")
    chunks = (len(pcm) - 240) // 5120

    model, tokenizer = load(str(args.text_model))
    cache = make_prompt_cache(model)
    prompt = mx.array(tokenizer.encode("Write a long story about a lighthouse keeper."))
    logits = model(prompt[None], cache=cache)
    token = mx.argmax(logits[:, -1], axis=-1)
    mx.eval(token)
    state = {"token": token, "emitted": 0}

    def decode_step():
        out = model(state["token"][:, None], cache=cache)
        state["token"] = mx.argmax(out[:, -1], axis=-1)
        mx.eval(state["token"])

    def atd_step(index):
        k = index % chunks
        state["emitted"] += len(detector.append(pcm[k * 5120 : (k + 1) * 5120], False))

    for _ in range(10):
        decode_step()
    _, steps_alone, elapsed_alone = run_schedule(
        decode_step, None, seconds=10.0, period_s=0.32
    )
    lat_alone, _, _ = run_schedule(lambda: None, atd_step, seconds=10.0, period_s=0.32)
    lat, steps_with, elapsed_with = run_schedule(
        decode_step, atd_step, seconds=args.seconds, period_s=0.32
    )
    report = {
        "decode_tok_s_alone": steps_alone / elapsed_alone,
        "decode_tok_s_with_atd": steps_with / elapsed_with,
        "atd_alone": summarize(lat_alone, args.skip),
        "atd_with_decode": summarize(lat, args.skip),
        "chunks": state["emitted"],
        "peak_bytes": mx.get_peak_memory(),
    }
    print(json.dumps(report, indent=1))
    if state["emitted"] < 10:
        raise SystemExit("ATD produced too few chunks")


if __name__ == "__main__":
    main()
