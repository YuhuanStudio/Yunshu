"""Measure one loaded Drama-3 TTS engine's first audio and real-time factor on gpuq."""

import argparse
import asyncio
import time
from pathlib import Path

from yunshu_engine.tts_engine import TTSEngine


async def measure(checkpoint: Path, text: str) -> None:
    import mlx.core as mx

    engine = TTSEngine(str(checkpoint))
    await engine.start()
    try:
        start = time.perf_counter()
        first = None
        pcm_bytes = 0
        async for chunk in engine.synthesize_stream(text):
            if chunk.get("error"):
                raise RuntimeError(chunk["error"])
            audio = chunk.get("audio") or b""
            if audio:
                if first is None:
                    first = time.perf_counter() - start
                    pcm_bytes -= 44  # streaming WAV header on the first chunk
                pcm_bytes += len(audio)
        elapsed = time.perf_counter() - start
        duration = pcm_bytes / (2 * engine.sample_rate)
        if first is None or duration <= 0:
            raise AssertionError("TTS returned no PCM audio")
        peak = await engine.run_on_mlx(mx.get_peak_memory)
        print(
            f"first audio: {first * 1000:.1f} ms; generation: {elapsed:.3f} s; audio: {duration:.3f} s; RTF: {elapsed / duration:.3f}; peak bytes: {peak}"
        )
        print("complete")
    finally:
        await engine.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--text", default="Hello, I am ready to help you today.")
    args = parser.parse_args()
    asyncio.run(measure(args.checkpoint, args.text))


if __name__ == "__main__":
    main()
