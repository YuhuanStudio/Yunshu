"""Serving-path probe for TTS / ASR decoders: 1 request vs 4 sequential vs 4 concurrent through the engine, plus the
upstream mlx-audio native batch API where one exists (real models; run through gpuq).

    audio_concurrency_probe.py --out result.json [--cases tts,asr,whisper_l,whisper_s,kokoro]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from yunshu_verify import paths as host  # noqa: E402  (machine paths: one source)

MODELS = os.environ.get("SVC_MODELS", str(host.MODELS_PRIMARY))
FIX = str(host.SVC_FIXTURES)
TEXTS = [
    "Hello, this is a test of speech synthesis.",
    "The quick brown fox jumps over the lazy dog near the river bank.",
    "Please remember to bring your umbrella because it will rain tomorrow.",
    "Concurrent requests should share the decode step, not queue behind each other.",
]
N = 4


def _mb() -> float:
    import mlx.core as mx

    return round(mx.get_active_memory() / 1e6, 1)


async def timed(coro_fns, concurrent: bool):
    t0 = time.perf_counter()
    if concurrent:
        res = await asyncio.gather(*(f() for f in coro_fns))
    else:
        res = [await f() for f in coro_fns]
    return time.perf_counter() - t0, res


async def run_case(name: str) -> dict:
    from yunshu_engine.model_manager import ModelType, instantiate_engine

    out: dict = {}
    if name == "tts":
        eng = await instantiate_engine(
            ModelType.TTS, f"{MODELS}/Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16", None
        )
        mk = lambda t: (
            lambda: eng.synthesize(t, instruct="A calm female voice", temperature=0.0)
        )  # noqa: E731
        await mk(TEXTS[0])()  # warm
        out["solo_s"], r = await timed([mk(TEXTS[0])], False)
        out["seq4_s"], r = await timed([mk(t) for t in TEXTS], False)
        out["conc4_s"], r = await timed([mk(t) for t in TEXTS], True)
        out["bytes"] = [len(b) for b in r]
        m = getattr(eng, "_model", None) or getattr(eng, "_tts", None)
        out["native_batch_supported"] = (
            bool(m.supports_tts_batch(instruct="x")) if m is not None else None
        )
        out["tts_model_type"] = getattr(
            getattr(m, "config", None), "tts_model_type", None
        )
    elif name in ("asr", "whisper_l", "whisper_s"):
        path = {
            "asr": "Qwen3-ASR-1.7B-bf16",
            "whisper_l": "whisper-large-v3-mlx",
            "whisper_s": "whisper-small-mlx",
        }[name]
        eng = await instantiate_engine(ModelType.ASR, f"{MODELS}/{path}", None)
        mk = lambda: eng.transcribe(f"{FIX}/asr_en.wav", language="en")  # noqa: E731
        await mk()
        out["solo_s"], r = await timed([mk], False)
        out["seq4_s"], r = await timed([mk] * N, False)
        out["conc4_s"], r = await timed([mk] * N, True)
        out["text"] = r[0]["text"].strip()[:80]
        out["audio_s"] = round(float(r[0].get("duration", 0)), 2)
        if name == "asr":
            m = eng._model

            def native():
                t0 = time.perf_counter()
                res = m.generate([f"{FIX}/asr_en.wav"] * N, batch_size=N, language="en")
                return time.perf_counter() - t0, res

            out["native_list_batch_s"] = round(native()[0], 3)
    elif name == "kokoro":
        eng = await instantiate_engine(ModelType.TTS, f"{MODELS}/Kokoro-82M-bf16", None)
        mk = lambda t: lambda: eng.synthesize(t, voice="af_heart")  # noqa: E731
        await mk(TEXTS[0])()
        out["solo_s"], _ = await timed([mk(TEXTS[0])], False)
        out["seq4_s"], _ = await timed([mk(t) for t in TEXTS], False)
        out["conc4_s"], _ = await timed([mk(t) for t in TEXTS], True)
    out["mb_loaded"] = _mb()
    await eng.stop()
    for k in ("solo_s", "seq4_s", "conc4_s"):
        if k in out:
            out[k] = round(out[k], 3)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases", default="tts,asr,whisper_l,whisper_s,kokoro")
    a = ap.parse_args()
    res = {}
    for n in a.cases.split(","):
        try:
            res[n] = asyncio.run(run_case(n))
        except Exception as exc:  # noqa: BLE001 - recorded
            import traceback

            traceback.print_exc()
            res[n] = {"error": f"{type(exc).__name__}: {exc}"}
        print(n, json.dumps(res[n]), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
