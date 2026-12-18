"""ATD agreement on audio as a Realtime session hears it: 16 kHz fixture -> 24 kHz client -> the session's streaming
linear 24 -> 16 kHz resampler. Reports how many raw and decoded events still match the checkpoint's reference rows
(parity itself is check_fish_atd.py on the untouched audio), and steady-state chunk latency."""

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_fish_atd import read_pcm  # noqa: E402

from yunshu_engine.turn_detect.audio_mel import MelCalibration  # noqa: E402
from yunshu_engine.turn_detect.detector import TurnDetector  # noqa: E402
from yunshu_engine.turn_detect.loader import load_checkpoint  # noqa: E402


def roundtrip_24k(pcm: np.ndarray) -> np.ndarray:
    """16 kHz float -> band-limited 24 kHz PCM16 -> RealtimeSession's streaming 24 -> 16 kHz resampler."""
    from yunshu_gateway.realtime.session import RealtimeSession

    x = pcm.astype(np.float64) * 32768
    n = len(x) * 3 // 2
    spectrum = np.fft.rfft(x)
    padded = np.zeros(n // 2 + 1, complex)
    padded[: len(spectrum)] = spectrum
    up = np.clip(np.fft.irfft(padded, n) * 1.5, -32768, 32767).astype("<i2").tobytes()
    holder, out = SimpleNamespace(), b""
    for i in range(0, len(up), 4800):
        out += RealtimeSession._resample_pcm16_linear(
            holder, up[i : i + 4800], 24000, 16000, "_state"
        )
    return np.frombuffer(out, "<i2").astype(np.float32) / 32768


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("fixtures", type=Path)
    args = parser.parse_args()
    weights, metadata = load_checkpoint(args.checkpoint)
    calibration = MelCalibration.load(args.checkpoint / "mel_calibration.json")
    total = raw_ok = decoded_ok = 0
    durations = []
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
        pcm = roundtrip_24k(read_pcm(args.fixtures / wav_name))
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
            if end > len(pcm):
                break
            start = time.perf_counter()
            chunks = detector.append(pcm[fed:end], row["state"] == "<|asst_playing|>")
            durations.append((time.perf_counter() - start) * 1000)
            fed = end
            for chunk in chunks:
                total += 1
                raw_ok += chunk.raw == row["raw"]
                decoded_ok += chunk.decoded == row["decoded"]
    if total == 0:
        raise SystemExit("no chunks decoded")
    steady = np.asarray(durations[6:])
    print(
        f"resampled path: raw {raw_ok}/{total}, decoded {decoded_ok}/{total}; "
        f"steady p50/p99 ms {np.percentile(steady, [50, 99])}"
    )


if __name__ == "__main__":
    main()
