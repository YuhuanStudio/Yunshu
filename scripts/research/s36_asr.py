"""SPEC-36: the ASR models through ``ASREngine``, sliced (YUNSHU_AUX_SLICE_MS=40) vs unsliced, in one process (no victim).

Modes (device jobs, through gpuq; ``score`` is CPU only):
  identity  per model and clip: transcript with slice 0 / 40 / 0 / 40 on a deterministic decode (temperature 0.0), the worst
            engine task, wall, real-time factor; Whisper's default fallback schedule repeated on one clip (why repeats differ)
  accuracy  per model on the LibriSpeech and FLEURS-zh sets: every utterance with slice 0 and 40, hypotheses kept for scoring
  defaults  language none, word timestamps and Whisper's seeded fallback schedule, sliced vs unsliced
  lid       Cohere with language auto on the 14-language sample clips: detected label vs the clip's language
  score     WER / CER from an accuracy jsonl (one text normaliser for every model)
Usage: python s36_asr.py MODE --models a,b --data DIR --out OUT.jsonl
The zh scorer needs `opencc-python-reimplemented` (research venv only: `uv pip install`, not a project dependency).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY_ROOT = HERE.parents[1] / "python"
sys.path.insert(0, str(HERE.parents[1] / "python"))
from yunshu_verify import paths as host  # noqa: E402

MODELS_DIR = host.MODELS_PRIMARY
MODELS = {
    "whisper-small": "whisper-small-mlx",
    "whisper-large-v3": "whisper-large-v3-mlx",
    "qwen3-asr": "Qwen3-ASR-1.7B-bf16",
    "cohere-2": "CohereLabs/cohere-transcribe-2.0",
    "cohere-2-nano": "CohereLabs/cohere-transcribe-2.0-nano",
}
S34 = host.BUILD_ROOT / "rsi/results/s34"
SPEECH = (
    "Please remind me that the quarterly review starts at nine tomorrow, and send the summary "
    "to the whole team before lunch."
)


# ---------------------------------------------------------------- scoring (CPU)


def edit_distance(a: list, b: list) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


_EN_NORM = None


def normalize_en(text: str) -> str:
    """Whisper's English normaliser (numbers, spellings, fillers), the same for every model."""
    global _EN_NORM
    if _EN_NORM is None:
        from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

        mapping = json.loads(
            (MODELS_DIR / "whisper-small-mlx/normalizer.json").read_text()
        )
        _EN_NORM = EnglishTextNormalizer(mapping)
    return _EN_NORM(text)


_T2S = None


def normalize_zh(text: str) -> str:
    """Simplified characters, no punctuation or spaces (FLEURS refs are simplified, character-spaced)."""
    global _T2S
    if _T2S is None:
        import opencc

        _T2S = opencc.OpenCC("t2s")
    text = unicodedata.normalize("NFKC", _T2S.convert(text))
    return "".join(c for c in text if unicodedata.category(c)[0] in "LN")


def score_set(rows: list[dict], lang: str) -> dict:
    """Corpus error rate: WER (en) / CER (zh) = sum of edits over sum of reference length."""
    errs = total = 0
    for r in rows:
        if lang == "zh":
            ref, hyp = list(normalize_zh(r["ref"])), list(normalize_zh(r["hyp"]))
        else:
            ref, hyp = normalize_en(r["ref"]).split(), normalize_en(r["hyp"]).split()
        errs += edit_distance(ref, hyp)
        total += len(ref)
    return {"errors": errs, "ref_units": total, "rate": errs / max(1, total)}


def gate_passes(path: str) -> bool:
    """Whether the engine's energy VAD pre-check lets this clip through (any 30 ms frame above its threshold)."""
    import wave

    import numpy as np

    with wave.open(path) as w:
        sr = w.getframerate()
        x = (
            np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(
                np.float32
            )
            / 32768.0
        )
    n = int(sr * 0.03)
    for i in range(0, len(x), n):
        f = x[i : i + n]
        if len(f) and float(np.sqrt(np.mean(f**2))) > 0.01:
            return True
    return False


# ---------------------------------------------------------------- device parts


def _set_slice(ms: int) -> None:
    os.environ["YUNSHU_AUX_SLICE_MS"] = str(ms)


def _wav_seconds(path: str) -> float:
    import wave

    with wave.open(path) as w:
        return w.getnframes() / w.getframerate()


def clips(data: Path) -> list[dict]:
    """The identity clips: the S34 synthetic 10 s / 70 s, the 330 s LibriSpeech concatenation, 3 LibriSpeech and 3 zh."""
    out = []
    for name, path, ref in (
        ("s34-10s", S34 / "clip-10s.wav", SPEECH),
        ("s34-70s", S34 / "clip-70s.wav", " ".join([SPEECH] * 7)),
    ):
        if path.exists():
            out.append({"name": name, "file": str(path), "ref": ref, "lang": "en"})
    long = json.loads((data / "long.json").read_text())
    out.append(
        {
            "name": "libri-long",
            "file": str(data / "long.wav"),
            "ref": long["ref"],
            "lang": "en",
        }
    )
    for lang, f in (("en", "libri.jsonl"), ("zh", "zh.jsonl")):
        for i, line in enumerate((data / f).read_text().splitlines()[:3]):
            r = json.loads(line)
            out.append(
                {
                    "name": f"{lang}-{i}",
                    "file": r["file"],
                    "ref": r["ref"],
                    "lang": lang,
                }
            )
    return out


async def _load(key: str):
    sys.path.insert(0, str(PY_ROOT))
    from yunshu_engine.asr_engine import ASREngine

    eng = ASREngine(str(MODELS_DIR / MODELS[key]))
    await eng.start()
    eng._vad = None  # measure the model, not the energy gate (see gate_passes)
    return eng


async def _one(
    eng, path: str, lang: str | None, slice_ms: int, extra: dict | None = None
):
    from yunshu_engine.mlx_executor import get_mlx_executor

    sys.path.insert(0, str(HERE))
    import mlx.core as mx
    from s34_trace import TaskTrace

    _set_slice(slice_ms)
    tr = TaskTrace(get_mlx_executor())
    mx.reset_peak_memory()
    before = mx.get_active_memory()
    t0 = time.perf_counter()
    try:
        r = await eng.transcribe(path, language=lang, temperature=0.0, **(extra or {}))
    finally:
        tr.stop()
    wall = time.perf_counter() - t0
    summ = tr.summary(3)
    summ["ws_gb"] = round((mx.get_peak_memory() - before) / 2**30, 3)
    return r, wall, summ


def _peak_gb() -> float:
    import mlx.core as mx

    return round(mx.get_peak_memory() / 2**30, 2)


async def mode_identity(models: list[str], data: Path, out: Path) -> None:
    def emit(rec: dict) -> None:
        print(json.dumps(rec, ensure_ascii=False), flush=True)
        with out.open("a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    cl = clips(data)
    for key in models:
        eng = await _load(key)
        emit({"model": key, "step": "loaded", "peak_gb": _peak_gb()})
        # warm-up: the first call compiles kernels
        await _one(eng, cl[0]["file"], cl[0]["lang"], 0)
        for c in cl:
            lang = c["lang"]
            texts: dict[int, list[str]] = {0: [], 40: []}
            for ms in (0, 40, 0, 40):
                r, wall, summ = await _one(eng, c["file"], lang, ms)
                texts[ms].append(r["text"])
                sec = _wav_seconds(c["file"])
                emit(
                    {
                        "model": key,
                        "clip": c["name"],
                        "slice_ms": ms,
                        "audio_s": round(sec, 1),
                        "wall_s": round(wall, 3),
                        "rtf": round(wall / sec, 4),
                        "tasks": summ["tasks"],
                        "worst_task_ms": round(summ["worst_ms"], 1),
                        "chars": len(r["text"]),
                        "ws_gb": summ["ws_gb"],
                    }
                )
            same = texts[0][0] == texts[0][1] == texts[40][0] == texts[40][1]
            emit(
                {
                    "model": key,
                    "clip": c["name"],
                    "same_text": same,
                    "repeat0_same": texts[0][0] == texts[0][1],
                    "text40": texts[40][1][:200],
                }
            )
        if key.startswith("whisper"):
            # the served default (no temperature): the fallback schedule; which windows fell back, and do repeats differ
            for name in ("s34-70s", "libri-long"):
                c = next(x for x in cl if x["name"] == name)
                reps = []
                for _ in range(3):
                    _set_slice(0)
                    r = await eng.transcribe(c["file"], language="en")
                    segs = r["segments"]
                    reps.append(
                        {
                            "text_hash": hash(r["text"]) & 0xFFFFFF,
                            "temps": sorted(
                                {round(s.get("temperature", 0.0), 1) for s in segs}
                            ),
                            "max_compression": round(
                                max(
                                    (s.get("compression_ratio", 0.0) for s in segs),
                                    default=0.0,
                                ),
                                2,
                            ),
                            "min_avg_logprob": round(
                                min(
                                    (s.get("avg_logprob", 0.0) for s in segs),
                                    default=0.0,
                                ),
                                2,
                            ),
                        }
                    )
                emit(
                    {
                        "model": key,
                        "clip": name,
                        "fallback_default_reps": reps,
                        "all_same": len({x["text_hash"] for x in reps}) == 1,
                    }
                )
        await eng.stop()


async def mode_accuracy(models: list[str], data: Path, out: Path) -> None:
    def emit(rec: dict) -> None:
        with out.open("a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    sets = {"libri": ("en", "libri.jsonl"), "zh": ("zh", "zh.jsonl")}
    for key in models:
        eng = await _load(key)
        first = json.loads((data / "libri.jsonl").read_text().splitlines()[0])
        await _one(eng, first["file"], "en", 0)
        for sname, (lang, f) in sets.items():
            if sname == "zh" and key == "whisper-small":
                pass  # measured too: the table says how bad a small model is on zh
            rows = [json.loads(x) for x in (data / f).read_text().splitlines()]
            for ms in (0, 40):
                wall = audio = 0.0
                for r in rows:
                    res, w, _ = await _one(eng, r["file"], lang, ms)
                    wall += w
                    audio += r["sec"]
                    emit(
                        {
                            "model": key,
                            "set": sname,
                            "slice_ms": ms,
                            "file": r["file"],
                            "ref": r["ref"],
                            "hyp": res["text"],
                            "lang_out": res.get("language"),
                            "wall_s": round(w, 4),
                            "sec": r["sec"],
                            "gate": gate_passes(r["file"]),
                        }
                    )
                print(
                    json.dumps(
                        {
                            "model": key,
                            "set": sname,
                            "slice_ms": ms,
                            "rtf": round(wall / audio, 4),
                        }
                    ),
                    flush=True,
                )
        emit({"model": key, "step": "done", "peak_gb": _peak_gb()})
        await eng.stop()


async def mode_lid(models: list[str], data: Path, out: Path) -> None:
    """Cohere on the model card's 28 sample clips: the label with language auto, transcript parity with the reference
    implementation's verbatim output (given the language), and word timestamps vs its ``words``."""
    sys.path.insert(0, str(PY_ROOT))
    for key in models:
        # each checkpoint's repo ships its own sample clips and reference outputs
        tests = data / ("cohere_tests_2" if key == "cohere-2" else "cohere_tests")
        samples = json.loads((tests / "samples.json").read_text())["samples"]
        eng = await _load(key)
        await _one(eng, str(tests / samples[0]["audio"]), samples[0]["language"], 40)
        for s in samples:
            f = str(tests / s["audio"])
            ref_out = s["outputs"]["verbatim"]
            rec = {"model": key, "file": s["audio"], "language": s["language"]}
            auto, wall, _ = await _one(
                eng, f, None, 40, {"transcript_mode": "verbatim"}
            )
            given, _, _ = await _one(
                eng,
                f,
                s["language"],
                40,
                {"transcript_mode": "verbatim", "timestamp_granularities": ["word"]},
            )
            rec.update(
                language_auto=auto["language"],
                auto_text_same_as_given=auto["text"] == given["text"],
                text_same_as_reference=given["text"] == ref_out["transcript"],
                hyp=given["text"],
                ref_impl=ref_out["transcript"],
                reference=s["reference"],
                wall_auto_s=round(wall, 3),
            )
            ours = [
                (w["word"], w.get("start"), w.get("end"))
                for w in given.get("words", [])
            ]
            theirs = ref_out["words"]
            if len(ours) == len(theirs) and ours:
                rec["word_time_max_abs_diff"] = round(
                    max(
                        max(abs(o[1] - t[1]), abs(o[2] - t[2]))
                        for o, t in zip(ours, theirs, strict=True)
                    ),
                    3,
                )
            rec["words_ours_theirs"] = [len(ours), len(theirs)]
            print(json.dumps(rec, ensure_ascii=False), flush=True)
            with out.open("a") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        await eng.stop()


async def mode_defaults(models: list[str], data: Path, out: Path) -> None:
    """The served default paths, sliced vs unsliced: no language (auto detection), word timestamps, and Whisper's default
    fallback schedule with the global random state seeded before each call (the fallback sub-generator must draw the same)."""
    import mlx.core as mx

    cl = {c["name"]: c for c in clips(data)}
    fail = 0
    for key in models:
        eng = await _load(key)
        await _one(eng, cl["en-0"]["file"], "en", 0)
        for name in ("s34-10s", "en-1", "zh-1"):
            res = {}
            for ms in (0, 40):
                r, _, summ = await _one(eng, cl[name]["file"], None, ms)
                res[ms] = (r["text"], r["language"])
            rec = {
                "model": key,
                "case": "language-none",
                "clip": name,
                "same": res[0] == res[40],
                "language": res[40][1],
                "text": res[40][0][:80],
            }
            fail += not rec["same"]
            print(json.dumps(rec, ensure_ascii=False), flush=True)
            with out.open("a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if key.startswith(("whisper", "cohere")):
            res = {}
            for ms in (0, 40):
                r, _, _ = await _one(
                    eng,
                    cl["en-1"]["file"],
                    "en",
                    ms,
                    {"timestamp_granularities": ["word"]},
                )
                res[ms] = [
                    (w["word"], w.get("start"), w.get("end"))
                    for w in r.get("words", [])
                ]
            rec = {
                "model": key,
                "case": "word-timestamps",
                "clip": "en-1",
                "same": res[0] == res[40] and len(res[0]) > 3,
                "words": len(res[0]),
            }
            fail += not rec["same"]
            print(json.dumps(rec), flush=True)
            with out.open("a") as f:
                f.write(json.dumps(rec) + "\n")
        if key.startswith("whisper"):
            # the random state is per thread: seed it on the MLX thread the engine runs on
            from yunshu_engine.mlx_executor import get_mlx_executor

            loop = asyncio.get_running_loop()
            res = {}
            for tag, ms in (("unsliced", 0), ("unsliced again", 0), ("sliced", 40)):
                await loop.run_in_executor(get_mlx_executor(), mx.random.seed, 1234)
                _set_slice(ms)
                r = await eng.transcribe(
                    cl["s34-70s"]["file"], language="en"
                )  # no temperature: the fallback schedule
                res[tag] = (
                    r["text"],
                    sorted(
                        {round(s.get("temperature", 0.0), 1) for s in r["segments"]}
                    ),
                )
            rec = {
                "model": key,
                "case": "fallback-seeded",
                "clip": "s34-70s",
                "seed_repeats_unsliced": res["unsliced"] == res["unsliced again"],
                "same": res["unsliced"] == res["sliced"],
                "temps": res["sliced"][1],
            }
            fail += not (rec["same"] and rec["seed_repeats_unsliced"])
            print(json.dumps(rec), flush=True)
            with out.open("a") as f:
                f.write(json.dumps(rec) + "\n")
        await eng.stop()
    if fail:
        raise SystemExit(f"{fail} default-path case(s) differ sliced vs unsliced")


def mode_score(inp: Path) -> None:
    rows = [json.loads(x) for x in inp.read_text().splitlines() if x.strip()]
    rows = [r for r in rows if "hyp" in r]
    table: dict[tuple, list] = {}
    for r in rows:
        table.setdefault((r["model"], r["set"], r["slice_ms"]), []).append(r)
    for (model, sname, ms), rs in sorted(table.items()):
        sc = score_set(rs, "zh" if sname == "zh" else "en")
        rtf = sum(r["wall_s"] for r in rs) / sum(r["sec"] for r in rs)
        print(
            json.dumps(
                {
                    "model": model,
                    "set": sname,
                    "slice_ms": ms,
                    "n": len(rs),
                    "metric": "CER" if sname == "zh" else "WER",
                    "rate": round(sc["rate"], 4),
                    "rtf": round(rtf, 4),
                }
            )
        )
    gate: dict[tuple, bool] = {}
    for r in rows:
        if "gate" in r:
            gate[(r["set"], r["file"])] = r["gate"]
    for sname in sorted({k[0] for k in gate}):
        n = sum(1 for k in gate if k[0] == sname)
        print(
            json.dumps(
                {
                    "set": sname,
                    "energy_gate_would_drop": sum(
                        not v for k, v in gate.items() if k[0] == sname
                    ),
                    "of": n,
                }
            )
        )
    # identity of sliced vs unsliced per utterance
    by: dict[tuple, dict] = {}
    for r in rows:
        by.setdefault((r["model"], r["set"], r["file"]), {})[r["slice_ms"]] = r["hyp"]
    for model in sorted({k[0] for k in by}):
        pairs = [v for k, v in by.items() if k[0] == model and 0 in v and 40 in v]
        same = sum(v[0] == v[40] for v in pairs)
        print(
            json.dumps(
                {"model": model, "identical_sliced_vs_unsliced": f"{same}/{len(pairs)}"}
            )
        )


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "mode", choices=["identity", "accuracy", "lid", "defaults", "score"]
    )
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--data", default=str(host.BUILD_ROOT / "tmp/s36/data"))
    ap.add_argument("--out", default="")
    ap.add_argument("--in", dest="inp", default="")
    a = ap.parse_args(argv)
    if a.mode == "score":
        mode_score(Path(a.inp))
        return 0
    models = [m for m in a.models.split(",") if m]
    bad = [m for m in models if m not in MODELS]
    if bad:
        raise SystemExit(f"unknown models {bad}")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fn = {
        "identity": mode_identity,
        "accuracy": mode_accuracy,
        "lid": mode_lid,
        "defaults": mode_defaults,
    }[a.mode]
    asyncio.run(fn(models, Path(a.data), out))
    print("complete", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
