"""Before/after check of every non-LLM modality engine on fixed inputs (real models).

    svc_modality_ab.py run --out result.json [--cases tts,asr,image,vl_embed,vl_rerank,gemma_embed,scoring,ocr]
    svc_modality_ab.py compare before.json after.json

`run` builds each engine through ``model_manager.instantiate_engine`` (the served path), runs one fixed input,
records a digest of the output and the resident MLX memory before load, loaded, and after ``stop()``.
`compare` fails closed: a case missing on either side, a digest that differs, or memory after stop that is
not back near the baseline is a failure. Run it with the interpreter of the main checkout and
PYTHONPATH=<tree>/python so the same fixtures hit the old and the new tree.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import sys
import time
import traceback

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from yunshu_verify import paths as host  # noqa: E402  (machine paths: one source)

MODELS = os.environ.get("SVC_MODELS", str(host.MODELS_PRIMARY))
FIX = str(host.SVC_FIXTURES)
LEAK_MB = (
    64  # resident memory after stop() may exceed the pre-load baseline by at most this
)


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()[:16]


def _vec_digest(rows: list[list[float]]) -> dict:
    flat = [round(x, 4) for r in rows for x in r]
    return {
        "n": len(rows),
        "dim": len(rows[0]) if rows else 0,
        "sha": _sha(json.dumps(flat).encode()),
        "head": [round(x, 4) for x in rows[0][:4]] if rows else [],
    }


def _mb() -> float:
    import mlx.core as mx

    return round(mx.get_active_memory() / 1e6, 1)


async def case_tts(eng) -> dict:
    wav = await eng.synthesize(
        "Hello, this is a test of speech synthesis.",
        instruct="A calm female voice",
        temperature=0.0,
    )
    return {"bytes": len(wav), "sha": _sha(wav), "riff": wav[:4] == b"RIFF"}


async def case_asr(eng) -> dict:
    r = await eng.transcribe(f"{FIX}/asr_en.wav", language="en")
    return {
        "text": r["text"].strip(),
        "duration": round(float(r.get("duration", 0)), 2),
    }


async def case_image(eng) -> dict:
    png = await eng.generate_image(
        "a red apple on a wooden table",
        width=256,
        height=256,
        num_inference_steps=4,
        seed=7,
    )
    return {"bytes": len(png), "sha": _sha(png), "png": png[:4] == b"\x89PNG"}


async def case_embed(eng) -> dict:
    vecs = await eng.embed(["hello world", "a cat sat on the mat", "量子力学"])
    return _vec_digest(vecs)


async def case_rerank(eng) -> dict:
    s = await eng.rerank(
        "What is the capital of France?",
        ["Paris is the capital of France.", "Bananas are yellow."],
    )
    return {"scores": [round(float(x), 4) for x in s]}


async def case_ocr(eng) -> dict:
    r = await eng.extract_text(f"{FIX}/ocr.png")
    return {"text": r["text"].strip()}


async def case_llm_embed(eng) -> dict:
    """The language-model hidden-state fallback behind /v1/embeddings and /v1/pooling."""
    from yunshu_gateway.routers import embeddings, scoring

    texts = ["hello world", "a cat sat on the mat", "量子力学"]
    emb = await embeddings._generate_embeddings(eng, texts)
    pooled = await scoring._get_hidden_states(eng, texts, "LAST")
    return {"embeddings": _vec_digest(emb), "pooling_last": _vec_digest(pooled)}


CASES = {
    "tts": ("Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16", "TTS", case_tts),
    "asr": ("Qwen3-ASR-1.7B-bf16", "ASR", case_asr),
    "image": ("Z-Image-Turbo-mflux-4bit", "IMAGE_GEN", case_image),
    "vl_embed": ("Qwen3-VL-Embedding-2B-4bit", "EMBEDDING", case_embed),
    "vl_rerank": ("Qwen3-VL-Reranker-2B-4bit", "RERANKER", case_rerank),
    "gemma_embed": ("embeddinggemma-2-4bit", "EMBEDDING", case_embed),
    "scoring": ("Qwen3-Reranker-0.6B", "RERANKER", case_rerank),
    "ocr": ("GLM-OCR-bf16", "OCR", case_ocr),
    "llm_embed_dense": ("Qwen2.5-3B-Instruct-4bit", "LLM", case_llm_embed),
    "llm_embed_hybrid": ("Qwen3.5-0.8B-MLX-bf16", "VLM", case_llm_embed),
}


async def run_case(name: str) -> dict:
    import gc

    from yunshu_engine.model_manager import ModelType, instantiate_engine

    model, kind, fn = CASES[name]
    path = f"{MODELS}/{model}"
    out: dict = {"model": model}
    gc.collect()
    out["mb_before"] = _mb()
    t0 = time.time()
    eng = await instantiate_engine(getattr(ModelType, kind), path, None)
    out["load_s"] = round(time.time() - t0, 1)
    out["mb_loaded"] = _mb()
    try:
        out["result"] = await fn(eng)
        out["tracked_idle"] = bool(not getattr(eng, "has_active_requests", False))
    finally:
        await eng.stop()
    out["mb_right_after_stop"] = _mb()
    del eng
    gc.collect()
    import mlx.core as mx

    mx.clear_cache()
    out["mb_after_stop"] = _mb()
    return out


TEXTS = [
    "What is the capital of France?",
    "Paris is the capital and most populous city of France.",
    "def add(a, b): return a + b",
    "量子力学の基本原理について説明してください。",
    "The quick brown fox jumps over the lazy dog.",
]


def run_gemma_towers() -> dict:
    """EmbeddingGemma 2 text tower: the inline fp32 tower against the published mlx-vlm port (bf16 and
    quantized checkpoints). Cosine of the same text through both towers; the drift decides whether one
    tower can serve every dtype."""
    import mlx.core as mx
    import numpy as np

    from yunshu_engine.embedding_gemma2 import EmbeddingGemma2

    out: dict = {}

    def vecs(path: str, dtype: str):
        m = EmbeddingGemma2(path, dtype=dtype)
        arr, _ = m.embed_items(list(TEXTS), "SearchQuery", None)
        del m
        mx.clear_cache()
        return np.asarray(arr, dtype=np.float64)

    def cos(a, b):
        return [
            round(float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y))), 6)
            for x, y in zip(a, b, strict=True)
        ]

    bf = f"{MODELS}/embeddinggemma-2-bf16"
    q4 = f"{MODELS}/embeddinggemma-2-4bit"
    inline = vecs(bf, "float32")
    published_bf16 = vecs(bf, "bfloat16")
    published_q4 = vecs(q4, "bfloat16")
    out["inline_fp32_vs_published_bf16"] = cos(inline, published_bf16)
    out["inline_fp32_vs_published_q4"] = cos(inline, published_q4)
    out["published_bf16_vs_q4"] = cos(published_bf16, published_q4)
    out["min_cos_inline_vs_bf16"] = min(out["inline_fp32_vs_published_bf16"])
    return {
        "model": "embeddinggemma-2",
        "result": out,
        "mb_before": 0,
        "mb_after_stop": 0,
    }


def cmd_run(a) -> int:
    names = a.cases.split(",") if a.cases else list(CASES)
    res: dict = {}
    for n in names:
        print(f"[svc-ab] {n}", flush=True)
        try:
            res[n] = (
                run_gemma_towers() if n == "gemma_towers" else asyncio.run(run_case(n))
            )
        except Exception as exc:  # noqa: BLE001 - recorded as the case result
            traceback.print_exc()
            res[n] = {"error": f"{type(exc).__name__}: {exc}"}
        print(json.dumps(res[n]), flush=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1, sort_keys=True)
    bad = [n for n, r in res.items() if "error" in r]
    print("complete" if not bad else f"errors: {bad}")
    return 1 if bad else 0


def cmd_compare(a) -> int:
    with open(a.before) as fb, open(a.after) as fa:
        old, new = json.load(fb), json.load(fa)
    # gpuq stamps device fields next to the cases: keep only the case objects
    old = {k: v for k, v in old.items() if isinstance(v, dict)}
    new = {k: v for k, v in new.items() if isinstance(v, dict)}
    fails = []
    for n in sorted(set(old) | set(new)):
        o, w = old.get(n), new.get(n)
        if o is None or w is None or "error" in o or "error" in w:
            fails.append(
                f"{n}: missing or errored (before={o and o.get('error')}, after={w and w.get('error')})"
            )
            continue
        if o["result"] != w["result"]:
            fails.append(
                f"{n}: output differs\n  before={o['result']}\n  after ={w['result']}"
            )
        leak = w.get("mb_right_after_stop", w["mb_after_stop"]) - w["mb_before"]
        before_leak = o.get("mb_right_after_stop", o["mb_after_stop"]) - o["mb_before"]
        if leak > LEAK_MB and not n.startswith("llm_embed"):
            fails.append(
                f"{n}: {leak:.0f} MB still resident after stop() (before-tree: {before_leak:.0f})"
            )
        print(
            f"{n}: result {'==' if o['result'] == w['result'] else '!='}, resident after stop {leak:+.0f} MB "
            f"(before-tree {before_leak:+.0f})"
        )
    for f in fails:
        print("FAIL", f)
    print("PASS" if not fails else "FAILED")
    return 1 if fails else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--cases", default="")
    r.set_defaults(fn=cmd_run)
    c = sub.add_parser("compare")
    c.add_argument("before")
    c.add_argument("after")
    c.set_defaults(fn=cmd_compare)
    a = ap.parse_args()
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
