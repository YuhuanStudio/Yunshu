"""Why one Whisper pass on 20 s of audio can take eight times the pass on 10 s (B-574), under gpuq.

    python scripts/research/whisper_repeat_probe.py <whisper model> <wav of one speaker, 16 kHz mono>

The same seconds twice: 20 s as recorded, and its first 10 s said twice. A repeated text compresses well, and Whisper
takes that for a loop and decodes again at higher temperatures. Prints wall time and each segment's temperature and
compression ratio.
"""

from __future__ import annotations

import sys
import tempfile
import time
import wave
from pathlib import Path


def first_seconds(source: str, seconds: float) -> tuple[bytes, int]:
    with wave.open(source, "rb") as w:
        if w.getsampwidth() != 2 or w.getnchannels() != 1:
            raise RuntimeError("need 16-bit mono")
        rate = w.getframerate()
        return w.readframes(int(seconds * rate)), rate


def write(path: Path, pcm: bytes, rate: int) -> str:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return str(path)


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    from mlx_audio.stt.utils import load_model

    model = load_model(argv[0])
    plain, rate = first_seconds(argv[1], 20)
    half, _ = first_seconds(argv[1], 10)
    with tempfile.TemporaryDirectory() as tmp:
        clips = {
            "as recorded": write(Path(tmp, "a.wav"), plain, rate),
            "10 s twice": write(Path(tmp, "b.wav"), half + half, rate),
        }
        model.generate(clips["as recorded"], language="en")  # warm
        for name, clip in clips.items():
            start = time.perf_counter()
            result = model.generate(clip, language="en")
            wall = time.perf_counter() - start
            segments = [
                (s.get("temperature"), round(float(s.get("compression_ratio", 0)), 2))
                for s in result.segments
            ]
            if not segments:
                raise RuntimeError(f"no segments for {name}")
            print(
                f"RESULT {name}: {wall:.2f}s (temperature, ratio)={segments}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
