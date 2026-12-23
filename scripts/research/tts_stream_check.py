"""Streamed speech on a real model (B-081, B-156): time to the first audio and to the last with and without
streaming, how far the streaming vocoder's samples are from the one-shot decode, and how long a stream goes on
after an interrupt.
"""

import argparse
import asyncio
import json
import os
import time
from pathlib import Path

import numpy as np

TEXTS = (
    "The museum opens at nine tomorrow. Bring a coat, because it will be cold in the morning, and we will wait "
    "outside for a while before the doors open.",
    "今天的会议改到星期四下午。请大家带上打印好的报告，我们会先看预算，然后讨论下一步的安排。",
)


def pcm(chunks: list[bytes]) -> np.ndarray:
    """The samples of streamed chunks; the first one carries the 44-byte WAV header."""
    return np.frombuffer(b"".join(chunks)[44:], "<i2").astype(np.float64)


def difference(one_shot: np.ndarray, streamed: np.ndarray) -> dict:
    n = min(len(one_shot), len(streamed))
    error = one_shot[:n] - streamed[:n]
    noise, signal = float(np.sum(error**2)), float(np.sum(one_shot[:n] ** 2))
    return {
        "samples": [len(one_shot), len(streamed)],
        "max_int16": int(np.abs(error).max()) if n else None,
        "snr_db": round(10 * np.log10(signal / noise), 1) if noise else None,
    }


def borders(chunks: list[bytes]) -> dict:
    """The largest sample-to-sample jump at a chunk border and the largest inside a chunk: a click at a border
    shows as the first standing above the second."""
    jumps = np.abs(np.diff(pcm(chunks)))
    ends = np.cumsum(
        [(len(c) - (44 if i == 0 else 0)) // 2 for i, c in enumerate(chunks)]
    )[:-1]
    at = [int(e) - 1 for e in ends if 0 < e <= len(jumps)]
    inside = np.delete(jumps, at)
    return {
        "chunks": len(chunks),
        "border_jump": int(jumps[at].max()) if at else None,
        "inside_jump": int(inside.max()) if len(inside) else None,
    }


# Orpheus adds random noise in every decode window, one-shot too: judged by borders and length, not by SNR
SENTENCES = (
    "The museum opens at nine tomorrow.",
    "Please bring a warm coat with you.",
    "We will meet by the main entrance.",
    "The tickets are already paid for.",
    "Lunch is served in the garden hall.",
    "The guide speaks English and French.",
    "Photography is allowed without flash.",
    "The last bus leaves at half past five.",
    "Children under six enter for free.",
    "See you all on Thursday morning.",
)


def seamless(rows: list[dict]) -> dict:
    """No border jump above the largest jump inside any chunk, and streamed length within 5 % of one-shot."""
    border = max(r["borders"]["border_jump"] or 0 for r in rows)
    inside = max(r["borders"]["inside_jump"] or 0 for r in rows)
    lengths = [r["difference"]["samples"] for r in rows]
    total = [sum(x[i] for x in lengths) for i in (0, 1)]
    length = abs(total[1] - total[0]) / total[0] * 100
    return {
        "largest_border_jump": border,
        "largest_inside_jump": inside,
        "length_differs_pct": round(length, 2),
        "worst_sentence_pct": round(max(abs(b - a) / a * 100 for a, b in lengths), 2),
        "on_by_default": border <= inside and length < 5,
    }


async def say(engine, text, cancel_after_first=False, **kw):
    cancel = asyncio.Event()
    start, first, cancelled, chunks = time.perf_counter(), None, None, []
    async for chunk in engine.synthesize_stream(
        text, seed=7, cancel_event=cancel, **kw
    ):
        if chunk.get("error"):
            raise RuntimeError(chunk["error"])
        if not chunk["audio"]:
            continue
        chunks.append(chunk["audio"])
        first = first or time.perf_counter()
        if cancel_after_first and cancelled is None:
            cancelled = time.perf_counter()
            cancel.set()
    # the thread is free again only when the running step is over
    await asyncio.get_running_loop().run_in_executor(engine._executor, lambda: None)
    end = time.perf_counter()
    row = {
        "first_ms": round(1000 * (first - start)),
        "total_ms": round(1000 * (end - start)),
    }
    if cancelled:
        row["after_interrupt_ms"] = round(1000 * (end - cancelled))
    return row, chunks


async def compare(engine, texts, **kw) -> list[dict]:
    """One model, each text four times: one-shot and streamed, each whole and interrupted."""
    rows = []
    for text in texts:
        os.environ["YUNSHU_TTS_STREAM_INTERVAL"] = "0"
        whole, reference = await say(engine, text, **kw)
        interrupted_whole, _ = await say(engine, text, cancel_after_first=True, **kw)
        os.environ["YUNSHU_TTS_STREAM_INTERVAL"] = "0.32"
        streamed, chunks = await say(engine, text, **kw)
        interrupted, _ = await say(engine, text, cancel_after_first=True, **kw)
        rows.append(
            {
                "one_shot": whole,
                "one_shot_interrupted": interrupted_whole,
                "streamed": streamed,
                "streamed_interrupted": interrupted,
                "difference": difference(pcm(reference), pcm(chunks)),
                "borders": borders(chunks),
            }
        )
        print(json.dumps(rows[-1]), flush=True)
    return rows


async def reference_recording(kokoro: Path, out: Path) -> dict:
    """A clip to clone from: CSM's own default voice prompts are in a gated repository."""
    from yunshu_engine.tts_engine import TTSEngine

    engine = TTSEngine(str(kokoro))
    await engine.start()
    _, chunks = await say(engine, SENTENCES[0] + " " + SENTENCES[1])
    await engine.stop()
    out.write_bytes(b"".join(chunks))
    return {"ref_audio": str(out), "ref_text": SENTENCES[0] + " " + SENTENCES[1]}


async def run(
    models: dict[str, Path], kokoro: Path | None, clip: Path | None = None
) -> dict:
    from yunshu_engine import speech_traits
    from yunshu_engine.tts_engine import TTSEngine

    result: dict = {}
    texts = {"qwen3_tts": TEXTS, "llama": SENTENCES, "sesame": SENTENCES[:3]}
    for name, path in models.items():
        kw = {}
        if name == "sesame":
            if kokoro is None or clip is None:
                raise SystemExit("CSM is checked by cloning: give --kokoro")
            kw = await reference_recording(kokoro, clip)
        engine = TTSEngine(str(path))
        await engine.start()
        await say(engine, "Hello there.", **kw)  # warm up
        result[name] = await compare(engine, texts[name], **kw)
        if name == "llama":
            result["llama_verdict"] = seamless(result[name])
            print(json.dumps(result["llama_verdict"]), flush=True)
        await engine.stop()
    if kokoro is None:
        return result

    engine = TTSEngine(str(kokoro))
    await engine.start()
    await say(engine, "Hello there.")
    rows = result["kokoro"] = []
    declared = speech_traits.SPEECH_TRAITS["kokoro"]
    for text in TEXTS[:1]:
        split, _ = await say(engine, text)
        speech_traits.SPEECH_TRAITS["kokoro"] = speech_traits.SpeechTraits()
        whole, _ = await say(engine, text)
        speech_traits.SPEECH_TRAITS["kokoro"] = declared
        rows.append({"first_sentence_apart": split, "as_before": whole})
        print(json.dumps(rows[-1]), flush=True)
    await engine.stop()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("qwen3_tts", "llama", "sesame", "kokoro"):  # llama is Orpheus
        parser.add_argument(f"--{name.replace('_', '-')}", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    given = {n: getattr(args, n) for n in ("qwen3_tts", "llama", "sesame")}
    models = {name: path for name, path in given.items() if path}
    result = asyncio.run(run(models, args.kokoro, args.out.with_suffix(".ref.wav")))
    args.out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
