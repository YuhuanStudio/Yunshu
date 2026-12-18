"""Run the three Fish ATD checkpoint fixtures against one converted model on gpuq."""

import argparse
import json
import time
import wave
from pathlib import Path

import mlx.core as mx
import numpy as np

from yunshu_engine.turn_detect.audio_mel import MelCalibration
from yunshu_engine.turn_detect.decode_chain import TURN_TOKEN_ORDER
from yunshu_engine.turn_detect.detector import TurnDetector
from yunshu_engine.turn_detect.loader import load_checkpoint


def read_pcm(path):
    with wave.open(str(path)) as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (
            1,
            2,
            16000,
        ):
            raise ValueError(f"expected 16 kHz mono PCM16: {path}")
        return (
            np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(
                np.float32
            )
            / 32768
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("fixtures", type=Path)
    args = parser.parse_args()
    weights, metadata = load_checkpoint(args.checkpoint)
    calibration = MelCalibration.load(args.checkpoint / "mel_calibration.json")
    total = matches = decode_mismatches = 0
    errors, durations = [], []
    for name, wav_name, preroll, soft, hard in (
        ("preroll4", "sample_speech.wav", 4, 906, 2000),
        ("preroll0", "sample_speech.wav", 0, 906, 2000),
        ("multiturn_reset", "sample_multiturn.wav", 4, 40, 50),
    ):
        fixture = [
            json.loads(line)
            for line in (args.fixtures / f"reference_chunks_{name}.jsonl")
            .read_text()
            .splitlines()
        ]
        pcm = read_pcm(args.fixtures / wav_name)
        detector = TurnDetector(
            weights,
            metadata,
            calibration,
            preroll_chunks=preroll,
            soft_limit=soft,
            hard_limit=hard,
        )
        fed = 0
        for row in fixture:
            end = (row["chunk"] + 1) * 5120 + 240
            start = time.perf_counter()
            chunks = detector.append(pcm[fed:end], row["state"] == "<|asst_playing|>")
            durations.append((time.perf_counter() - start) * 1000)
            fed = end
            if len(chunks) != 1:
                raise AssertionError(
                    f"{name} chunk {row['chunk']}: got {len(chunks)} results"
                )
            chunk = chunks[0]
            total += 1
            matches += chunk.raw == row["raw"]
            errors.extend(
                abs(value - row["logits"][token])
                for token, value in zip(TURN_TOKEN_ORDER, chunk.logits, strict=True)
            )
            if (
                chunk.aggregated != row["aggregated"]
                or chunk.decoded != row["decoded"]
                or chunk.reset_reason != row["reset_reason"]
            ):
                decode_mismatches += 1
                print(f"decode mismatch {name} chunk {row['chunk']}: {chunk}")
        print(f"{name}: completed {len(fixture)} chunks")
    print(
        f"raw parity {matches}/{total}; max logit error {max(errors):.6f}; p50/p99 ms {np.percentile(durations, [50, 99])}; peak bytes {mx.get_peak_memory()}"
    )
    if matches != total or decode_mismatches:
        raise AssertionError(f"parity failed: {decode_mismatches} decoded mismatches")
    print("complete")


if __name__ == "__main__":
    main()
