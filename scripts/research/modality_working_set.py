"""Measure the real working set of each non-LLM modality (input to the MemoryLedger estimates).

One process, one modality, one model. For every request size it records, in bytes:
  base       active memory after load + clear_cache (the weights, i.e. what the weights lease must say)
  peak       mx.get_peak_memory() during the request (reset before)
  work       peak - base (the per-request workspace the ledger has to reserve)
  retained   active memory right after the request, before clear_cache, minus base
  after      active memory after clear_cache, minus base (what idle trim returns / what really stays)
Results go to --out as JSON lines. Run through gpuq only (never directly on the shared machine).
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import math
import struct
import sys
import tempfile
import time
import wave
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from yunshu_verify import paths as host  # noqa: E402  (machine paths: one source)


def _clear() -> None:
    """Sync + collect + release the buffer pool, on the MLX executor thread like the engines do."""
    from yunshu_engine.mlx_executor import get_mlx_executor, sync_and_clear_cache

    gc.collect()
    get_mlx_executor().submit(sync_and_clear_cache).result()


def _footprint() -> int:
    from yunshu_engine.memory_admission import process_footprint

    return process_footprint()


class Probe:
    def __init__(self, out: Path, modality: str, model: str) -> None:
        self.out = out
        self.meta = {"modality": modality, "model": Path(model).name}
        self.base = 0
        self.errors = 0

    def set_base(self) -> None:
        _clear()
        self.base = mx.get_active_memory()
        self.record("base", {"base_bytes": self.base})

    def record(self, case: str, row: dict) -> None:
        row = {**self.meta, "case": case, **row}
        with self.out.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)

    async def measure(self, case: str, make, **extra) -> None:
        _clear()
        mx.reset_peak_memory()
        before = mx.get_active_memory()
        t0 = time.perf_counter()
        err = None
        try:
            await make()
        except Exception as exc:  # a refused / failing size is a result too
            err = f"{type(exc).__name__}: {str(exc)[:200]}"
            self.errors += 1
        wall = time.perf_counter() - t0
        peak = mx.get_peak_memory()
        retained = mx.get_active_memory()
        _clear()
        after = mx.get_active_memory()
        self.record(
            case,
            {
                **extra,
                "wall_s": round(wall, 3),
                "before_over_base": before - self.base,
                "peak_bytes": peak,
                "work_bytes": peak - self.base,
                "retained_bytes": retained - self.base,
                "after_clear_bytes": after - self.base,
                "footprint_bytes": _footprint(),
                "error": err,
            },
        )


def _wav(path: Path, seconds: float, rate: int = 16000) -> None:
    n = int(seconds * rate)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        frames = b"".join(
            struct.pack("<h", int(3000 * math.sin(2 * math.pi * 220 * i / rate)))
            for i in range(n)
        )
        w.writeframes(frames)


def _speech(path: Path, seconds: float) -> None:
    """Real speech (macOS ``say``) repeated to ``seconds``; a tone is not transcribed."""
    import subprocess

    raw = path.with_suffix(".src.wav")
    subprocess.run(
        [
            "say",
            "-o",
            str(raw),
            "--data-format=LEI16@16000",
            "working set measurement of the speech model. " * 4,
        ],
        check=True,
    )
    with wave.open(str(raw)) as r:
        frames = r.readframes(r.getnframes())
    need = int(seconds * 16000) * 2
    data = (frames * (need // max(len(frames), 1) + 1))[:need]
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(data)


async def run_image(engine, probe: Probe, args) -> None:
    for side in args.image_sides:
        await probe.measure(
            f"image_{side}",
            lambda s=side: engine.generate_image(
                "a red fox in snow", width=s, height=s, num_inference_steps=4, seed=1
            ),
            width=side,
            height=side,
            steps=4,
        )


def _tts_kw(args) -> dict:
    return {"instruct": "a calm clear voice"} if "VoiceDesign" in args.model else {}


async def run_tts(engine, probe: Probe, args) -> None:
    base = "The quick brown fox jumps over the lazy dog. "
    for reps in (1, 2, 4, 8, 16, 64):
        text = base * reps
        await probe.measure(
            f"tts_{len(text)}ch",
            lambda t=text: engine.synthesize(t, **_tts_kw(args)),
            chars=len(text),
        )


async def run_asr(engine, probe: Probe, args) -> None:
    d = Path(tempfile.mkdtemp(prefix="ws_asr_", dir=args.scratch))
    for secs in (5, 30, 120, 300):
        p = d / f"a{secs}.wav"
        _speech(p, secs)
        await probe.measure(
            f"asr_{secs}s", lambda p=p: engine.transcribe(str(p)), seconds=secs
        )


async def run_embed(engine, probe: Probe, args) -> None:
    word = "memory working set measurement "
    for n_items, words in ((1, 16), (8, 64), (32, 256), (8, 1024)):
        texts = [word * (words // 4)] * n_items
        await probe.measure(
            f"embed_{n_items}x{words}w",
            lambda t=texts: engine.embed(t),
            items=n_items,
            words=words,
        )


async def run_rerank(engine, probe: Probe, args) -> None:
    word = "memory working set measurement "
    for n_docs, words in ((1, 32), (8, 128), (32, 512)):
        docs = [word * (words // 4)] * n_docs
        await probe.measure(
            f"rerank_{n_docs}x{words}w",
            lambda d=docs: engine.rerank("working set", d),
            docs=n_docs,
            words=words,
        )


async def run_ocr(engine, probe: Probe, args) -> None:
    from PIL import Image, ImageDraw

    d = Path(args.media or tempfile.mkdtemp(prefix="ws_ocr_", dir=args.scratch))
    for side in (512, 1024, 2048):
        img = Image.new("RGB", (side, side), "white")
        draw = ImageDraw.Draw(img)
        for row in range(0, side - 40, 40):
            draw.text(
                (20, row + 10), "Working set measurement line %d" % row, fill="black"
            )
        p = d / f"ocr_{side}.png"
        img.save(p)
        await probe.measure(
            f"ocr_{side}px", lambda p=p: engine.extract_text(str(p)), side=side
        )


async def _warm_image(engine, args) -> None:
    await engine.generate_image(
        "warm", width=512, height=512, num_inference_steps=1, seed=0
    )


async def _warm_tts(engine, args) -> None:
    await engine.synthesize("Warm up.", **_tts_kw(args))


async def _warm_asr(engine, args) -> None:
    p = Path(tempfile.mkdtemp(prefix="ws_asr_warm_", dir=args.scratch)) / "w.wav"
    _speech(p, 3)
    await engine.transcribe(str(p))


async def _warm_embed(engine, args) -> None:
    await engine.embed(["warm"])


async def _warm_rerank(engine, args) -> None:
    await engine.rerank("warm", ["warm"])


async def _warm_ocr(engine, args) -> None:
    from PIL import Image

    p = Path(args.media or args.scratch) / "ocr_warm.png"
    Image.new("RGB", (256, 256), "white").save(p)
    await engine.extract_text(str(p))


warm = {
    "image": _warm_image,
    "tts": _warm_tts,
    "asr": _warm_asr,
    "embed": _warm_embed,
    "rerank": _warm_rerank,
    "ocr": _warm_ocr,
}

MODALITIES = {
    "image": ("yunshu_engine.image_engine", "ImageGenEngine", run_image),
    "tts": ("yunshu_engine.tts_engine", "TTSEngine", run_tts),
    "asr": ("yunshu_engine.asr_engine", "ASREngine", run_asr),
    "embed": ("yunshu_engine.vl_embedding_engine", "VLEmbeddingEngine", run_embed),
    "rerank": ("yunshu_engine.scoring_engine", "TextScoringEngine", run_rerank),
    "ocr": ("yunshu_engine.ocr_engine", "OCREngine", run_ocr),
}


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("modality", choices=sorted(MODALITIES))
    ap.add_argument("model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scratch", default=str(host.BUILD_ROOT / "tmp"))
    ap.add_argument("--media", default=None)
    ap.add_argument(
        "--image-sides", type=int, nargs="+", default=[512, 768, 1024, 1280, 1536, 2048]
    )
    args = ap.parse_args()
    Path(args.scratch).mkdir(parents=True, exist_ok=True)
    mod, cls_name, runner = MODALITIES[args.modality]
    cls = getattr(__import__(mod, fromlist=[cls_name]), cls_name)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    probe = Probe(out, args.modality, args.model)
    _clear()
    start_active = mx.get_active_memory()
    engine = cls(args.model)
    await engine.start()
    await warm[args.modality](
        engine, args
    )  # first-use lazy weights must not count as workspace
    probe.set_base()
    probe.record(
        "load",
        {"weights_bytes": probe.base - start_active, "peak_load": mx.get_peak_memory()},
    )
    try:
        await runner(engine, probe, args)
    finally:
        await engine.stop()
    probe.record("done", {"errors": probe.errors})
    return 1 if probe.errors else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
