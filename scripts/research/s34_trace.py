"""SPEC-34 probe: which closures hold the MLX thread, and for how long, during one aux call (in-process, no victim).

``TaskTrace`` wraps the submit of the one MLX executor and records (name, start, end) per closure; the longest
closure is the decode gap the call causes beside a decode (the gap is one closure, whatever else is queued).
Usage (device job, through gpuq):  python s34_trace.py {ocr|asr|tts} --out OUT.jsonl
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path

PY_ROOT = Path(__file__).resolve().parents[2] / "python"
sys.path.insert(0, str(PY_ROOT))
from yunshu_verify import paths as host  # noqa: E402

MODELS = host.MODELS_PRIMARY


def _name(fn) -> str:
    fn = getattr(fn, "__wrapped__", fn)
    inner = getattr(fn, "func", fn)
    return getattr(inner, "__qualname__", None) or repr(inner)[:60]


class TaskTrace:
    """Records every closure queued on an executor; ``stop()`` restores the original submit."""

    def __init__(self, executor):
        self.executor = executor
        self.rows: list[dict] = []
        self._orig = executor.submit
        executor.submit = self._submit  # instance attribute shadows the method

    def _submit(self, fn, /, *args, **kwargs):
        name = _name(fn)

        def run(*a, **k):
            t0 = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                self.rows.append(
                    {"task": name, "t0": t0, "ms": (time.perf_counter() - t0) * 1e3}
                )

        return self._orig(run, *args, **kwargs)

    def stop(self):
        del self.executor.submit

    def summary(self, top: int = 8) -> dict:
        by: dict[str, dict] = {}
        for r in self.rows:
            d = by.setdefault(r["task"], {"n": 0, "total_ms": 0.0, "max_ms": 0.0})
            d["n"] += 1
            d["total_ms"] += r["ms"]
            d["max_ms"] = max(d["max_ms"], r["ms"])
        ranked = sorted(by.items(), key=lambda kv: -kv[1]["max_ms"])[:top]
        return {
            "tasks": len(self.rows),
            "worst_ms": max((r["ms"] for r in self.rows), default=0.0),
            "by_task": {
                k: {kk: round(vv, 1) for kk, vv in v.items()} for k, v in ranked
            },
        }


async def _ocr(out: Path) -> dict:
    sys.path.insert(0, str(Path(__file__).parent))

    import tempfile

    import s28_coexist as sc

    from yunshu_engine import settings
    from yunshu_engine.mlx_executor import get_mlx_executor
    from yunshu_engine.ocr_engine import OCREngine

    media = Path(
        settings.get("YUNSHU_MEDIA_DIR") or Path(tempfile.gettempdir()) / "yunshu_media"
    )
    media.mkdir(parents=True, exist_ok=True)
    shot = media / "s34-shot.png"
    sc.make_screenshot(shot)
    import functools

    from yunshu_engine.batch_runner import BatchRunner
    from yunshu_engine.round_driver.driver import RoundDriver

    stages: list[dict] = []

    def wrap(cls, name):
        orig = getattr(cls, name)

        @functools.wraps(orig)
        def run(self, *a, **k):
            t0 = time.perf_counter()
            try:
                return orig(self, *a, **k)
            finally:
                stages.append({"stage": name, "ms": (time.perf_counter() - t0) * 1e3})

        setattr(cls, name, run)

    if os.environ.get("S34_EVAL_EMBEDS"):
        # experiment: evaluate the image embeddings inside prepare_media, so the vision tower's time is its own stage
        import mlx.core as mx

        orig_pm = BatchRunner.prepare_media

        @functools.wraps(orig_pm)
        def pm(self, *a, **k):
            ids, kw, salt = orig_pm(self, *a, **k)
            t0 = time.perf_counter()
            mx.eval([v for v in kw.values() if isinstance(v, mx.array)])
            stages.append(
                {"stage": "vision_eval", "ms": (time.perf_counter() - t0) * 1e3}
            )
            return ids, kw, salt

        BatchRunner.prepare_media = pm
    wrap(BatchRunner, "prepare_media")
    wrap(RoundDriver, "_prefill_step")
    eng = OCREngine(str(MODELS / "GLM-OCR-bf16"))
    await eng.start()
    res = []
    texts: dict[int, list[str]] = {}
    for rep, ms in enumerate((0, 40, 0, 40, 40)):
        _set_slice(ms)
        tr = TaskTrace(get_mlx_executor())
        t0 = time.perf_counter()
        r = await eng.extract_text(str(shot))
        wall = time.perf_counter() - t0
        tr.stop()
        big = sorted(stages, key=lambda x: -x["ms"])[:6]
        stages.clear()
        texts.setdefault(ms, []).append(r["text"])
        res.append(
            {
                "rep": rep,
                "slice_ms": ms,
                "stages_top": [
                    {"stage": b["stage"], "ms": round(b["ms"], 1)} for b in big
                ],
                "wall_s": round(wall, 3),
                "chars": len(r["text"]),
                "completion_tokens": r["completion_tokens"],
                "prompt_tokens": r["prompt_tokens"],
                **tr.summary(),
            }
        )
        print(json.dumps(res[-1]), flush=True)
    await eng.stop()
    cer = {k: round(sc.cer(texts[0][0], v[-1]), 4) for k, v in texts.items()}
    same = texts[0][0] == texts[0][1] == texts[40][0] == texts[40][1] == texts[40][2]
    res.append({"identity": {"same_text": same, "cer_vs_slice0": cer}})
    print(json.dumps(res[-1]), flush=True)
    return {"cell": "ocr", "reps": res}


def _wav_concat(wavs: list[bytes], repeat: int) -> bytes:
    import io
    import wave

    out = io.BytesIO()
    frames = b""
    params = None
    for _ in range(repeat):
        for w in wavs:
            with wave.open(io.BytesIO(w)) as r:
                params = r.getparams()
                frames += r.readframes(r.getnframes())
    with wave.open(out, "wb") as o:
        o.setparams(params)
        o.writeframes(frames)
    return out.getvalue()


def _set_slice(ms: int) -> None:
    import os

    os.environ["YUNSHU_AUX_SLICE_MS"] = str(ms)


async def _asr(out: Path) -> dict:
    """Qwen3-ASR and whisper-small on a 10 s and a 70 s clip, slice 0 vs 40: transcript identity and the worst task."""
    sys.path.insert(0, str(Path(__file__).parent))
    import s28_coexist as sc

    from yunshu_engine.asr_engine import ASREngine
    from yunshu_engine.mlx_executor import get_mlx_executor
    from yunshu_engine.tts_engine import TTSEngine

    tts = TTSEngine(str(MODELS / "Kokoro-82M-bf16"))
    await tts.start()
    base = await tts.synthesize(sc_text(sc), voice="af_heart")
    await tts.stop()
    clips = {"10s": _wav_concat([base], 1), "70s": _wav_concat([base], 7)}
    rows = []
    for model in ("Qwen3-ASR-1.7B-bf16", "whisper-small-mlx"):
        eng = ASREngine(str(MODELS / model))
        await eng.start()
        for cname, wav in clips.items():
            p = out.with_name(f"clip-{cname}.wav")
            p.write_bytes(wav)
            texts = {}
            for ms in (0, 40, 0, 40):
                _set_slice(ms)
                tr = TaskTrace(get_mlx_executor())
                t0 = time.perf_counter()
                r = await eng.transcribe(str(p))
                wall = time.perf_counter() - t0
                tr.stop()
                texts.setdefault(ms, []).append(r["text"])
                row = {
                    "model": model,
                    "clip": cname,
                    "slice_ms": ms,
                    "wall_s": round(wall, 3),
                    "chars": len(r["text"]),
                    **tr.summary(4),
                }
                rows.append(row)
                print(json.dumps(row), flush=True)
            same = texts[0][0] == texts[40][0] == texts[40][1]
            ref = sc_text(sc) if cname == "10s" else " ".join([sc_text(sc)] * 7)
            wers = {k: round(sc.wer(ref, v[-1]), 4) for k, v in texts.items()}
            rows.append({"model": model, "clip": cname, "same_text": same, "wer": wers})
            print(json.dumps(rows[-1]), flush=True)
        await eng.stop()
    return {"cell": "asr", "rows": rows}


def sc_text(_sc) -> str:
    return _SPEECH


_SPEECH = (
    "Please remind me that the quarterly review starts at nine tomorrow, and send the summary "
    "to the whole team before lunch."
)


async def _tts(out: Path) -> dict:
    """Qwen3-TTS, seed fixed, slice 0 vs 40: waveform identity and the worst task."""
    import io
    import wave

    import numpy as np

    from yunshu_engine.mlx_executor import get_mlx_executor
    from yunshu_engine.tts_engine import TTSEngine

    eng = TTSEngine(str(MODELS / "Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16"))
    await eng.start()
    rows = []
    audio = {}
    for text_name, text in (("short", _SPEECH[:90]), ("long", _SPEECH)):
        for ms in (0, 40, 0, 40):
            _set_slice(ms)
            tr = TaskTrace(get_mlx_executor())
            t0 = time.perf_counter()
            wav = await eng.synthesize(text, voice="alloy", seed=7)
            wall = time.perf_counter() - t0
            tr.stop()
            with wave.open(io.BytesIO(wav)) as r:
                a = np.frombuffer(r.readframes(r.getnframes()), dtype=np.int16)
            audio.setdefault((text_name, ms), []).append(a)
            row = {
                "text": text_name,
                "slice_ms": ms,
                "wall_s": round(wall, 3),
                "samples": int(len(a)),
                **tr.summary(4),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
        a0, a40 = audio[(text_name, 0)], audio[(text_name, 40)]
        n = min(len(a0[0]), len(a40[0]))
        diff = (
            int(np.max(np.abs(a0[0][:n].astype(int) - a40[0][:n].astype(int))))
            if n
            else -1
        )
        row = {
            "text": text_name,
            "repeat_exact_0": bool(np.array_equal(a0[0], a0[1])),
            "repeat_exact_40": bool(np.array_equal(a40[0], a40[1])),
            "len_0_40": [len(a0[0]), len(a40[0])],
            "max_abs_int16_diff": diff,
            "sample_exact": bool(np.array_equal(a0[0], a40[0])),
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
    await eng.stop()
    return {"cell": "tts", "rows": rows}


def main(argv: list[str]) -> int:
    kind, out = argv[1], Path(argv[argv.index("--out") + 1])
    sys.path.insert(0, str(PY_ROOT))
    fn = {"ocr": _ocr, "asr": _asr, "tts": _tts}.get(kind)
    if fn is None:
        raise SystemExit(f"unknown cell {kind}")
    row = asyncio.run(fn(out))
    out.write_text(json.dumps(row) + "\n")
    print("complete", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
