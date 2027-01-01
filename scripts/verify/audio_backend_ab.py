"""MS-094: our ASR / TTS engines against the plain mlx-audio model call they wrap (real models; run through gpuq).

For each case the SAME loaded-by-us-or-upstream model is asked the same thing twice: directly (``model.generate``, the
whole of what ``mlx_audio.server`` would do per request) and through ``ASREngine`` / ``TTSEngine`` (what the gateway
runs). Reports wall time per call (median of REPS), whether the output is identical, and what the engine adds.

    audio_backend_ab.py --out result.json [--cases asr,whisper_s,whisper_l,tts,kokoro]
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import os
import statistics
import time
import wave

import numpy as np

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from yunshu_verify import paths as host  # noqa: E402  (machine paths: one source)

MODELS = os.environ.get("SVC_MODELS", str(host.MODELS_PRIMARY))
FIX = str(host.SVC_FIXTURES)
REPS = 3
TEXT = "The quick brown fox jumps over the lazy dog near the river bank."
ASR = {
    "asr": "Qwen3-ASR-1.7B-bf16",
    "whisper_s": "whisper-small-mlx",
    "whisper_l": "whisper-large-v3-mlx",
}


def med(fn, reps=REPS):
    ts = []
    out = None
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn()
        ts.append(time.perf_counter() - t0)
    return round(statistics.median(ts), 3), out


async def amed(fn, reps=REPS):
    ts = []
    out = None
    for _ in range(reps):
        t0 = time.perf_counter()
        out = await fn()
        ts.append(time.perf_counter() - t0)
    return round(statistics.median(ts), 3), out


async def asr_case(name: str) -> dict:
    from yunshu_engine.model_manager import ModelType, instantiate_engine

    wav = f"{FIX}/asr_en.wav"
    eng = await instantiate_engine(ModelType.ASR, f"{MODELS}/{ASR[name]}", None)
    m = eng._model  # the very model the engine serves
    m.generate(wav, language="en")  # warm
    t_dir, res = med(lambda: m.generate(wav, language="en"))
    t_eng, out = await amed(lambda: eng.transcribe(wav, language="en"))
    r = {
        "direct_s": t_dir,
        "engine_s": t_eng,
        "overhead_ms": round((t_eng - t_dir) * 1000, 1),
        "text_equal": (res.text or "").strip() == out["text"].strip(),
        "text": out["text"].strip()[:80],
        "engine_adds": sorted(k for k in out if k not in ("text",)),
    }
    await eng.stop()
    return r


async def tts_case(name: str) -> dict:
    import mlx.core as mx

    from yunshu_engine.model_manager import ModelType, instantiate_engine

    path = {"tts": "Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16", "kokoro": "Kokoro-82M-bf16"}[
        name
    ]
    eng = await instantiate_engine(ModelType.TTS, f"{MODELS}/{path}", None)
    m = eng._model
    kw = (
        {"instruct": "A calm female voice", "temperature": 0.0}
        if name == "tts"
        else {"voice": "af_heart"}
    )

    def direct():
        mx.random.seed(0)
        parts = [np.array(r.audio) for r in m.generate(text=TEXT, verbose=False, **kw)]
        return np.concatenate(parts)

    direct()  # warm
    t_dir, a = med(direct)

    async def via():
        return await eng.synthesize(TEXT, seed=0, **kw)

    await via()
    t_eng, b = await amed(via)
    with wave.open(io.BytesIO(b)) as w:
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    ref = (np.clip(a.flatten(), -1, 1) * 32767).astype(np.int16)
    n = min(len(pcm), len(ref))
    r = {
        "direct_s": t_dir,
        "engine_s": t_eng,
        "overhead_ms": round((t_eng - t_dir) * 1000, 1),
        "samples_direct": int(len(ref)),
        "samples_engine": int(len(pcm)),
        "pcm_equal": bool(len(pcm) == len(ref) and np.array_equal(pcm, ref)),
        "max_abs_diff_of_overlap": int(np.abs(pcm[:n].astype(np.int32) - ref[:n]).max())
        if n
        else None,
        "audio_s": round(len(pcm) / int(getattr(m, "sample_rate", 24000)), 2),
    }
    r["rtf_engine"] = round(t_eng / max(r["audio_s"], 1e-6), 3)
    await eng.stop()
    return r


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases", default="asr,whisper_s,whisper_l,tts,kokoro")
    a = ap.parse_args()
    res = {}
    for n in a.cases.split(","):
        try:
            res[n] = asyncio.run(asr_case(n) if n in ASR else tts_case(n))
        except Exception as exc:  # noqa: BLE001 - recorded
            import traceback

            traceback.print_exc()
            res[n] = {"error": f"{type(exc).__name__}: {exc}"}
        print("RESULT", n, json.dumps(res[n]), flush=True)
    print("JSON", json.dumps(res), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
