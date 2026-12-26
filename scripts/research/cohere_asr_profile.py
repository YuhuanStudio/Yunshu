"""Where the time of a Cohere Transcribe request goes on the served path (B-567), and what it gets wrong.

    python scripts/research/cohere_asr_profile.py <model> <data dir> <out.jsonl> [--limit N]

``data dir`` is what ``scripts/data/fetch_asr_clips.py`` writes (libri.jsonl, zh.jsonl, long.wav); a long Chinese recording is joined from
the zh clips here. One process, one ``ASREngine``, the call the server makes. Stages are read from time stamps at the
model's own seams (features, the decoder projection, the first decode), so the measured path is unchanged. A device job
(gpuq, --quiet). Exits nonzero at the first request that gives no text.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
import time
import unicodedata
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

STAGES = ("audio_and_cuts", "features", "encoder", "decode", "rest")


def stages(
    marks: list[tuple[str, float]], start: float, end: float
) -> dict[str, float]:
    """``marks``: ("features0"/"features1"/"encoded", time) in call order, one triple per chunk."""
    out = dict.fromkeys(STAGES, 0.0)
    features = [t for k, t in marks if k == "features0"]
    ready = [t for k, t in marks if k == "features1"]
    encoded = [t for k, t in marks if k == "encoded"]
    if not features or not (len(features) == len(ready) == len(encoded)):
        raise RuntimeError(f"unexpected marks: {[k for k, _ in marks]}")
    out["audio_and_cuts"] = features[0] - start
    for i in range(len(features)):
        out["features"] += ready[i] - features[i]
        out["encoder"] += encoded[i] - ready[i]
        following = features[i + 1] if i + 1 < len(features) else end
        out["decode"] += following - encoded[i]
    out["rest"] = max(0.0, end - start - sum(out.values()))
    return out


def plain(text: str) -> str:
    """Letters and digits only, lower case (CER for Chinese)."""
    return "".join(
        c for c in unicodedata.normalize("NFKC", text).lower() if c.isalnum()
    )


def long_zh(rows: list[dict], out: Path, seconds: float = 200.0) -> dict:
    """The first zh clips joined with 0.5 s of silence until ``seconds``."""
    frames, texts, total, rate = [], [], 0.0, None
    for r in rows:
        with wave.open(r["file"], "rb") as w:
            if w.getsampwidth() != 2 or w.getnchannels() != 1:
                raise RuntimeError(f"not 16-bit mono: {r['file']}")
            rate = rate or w.getframerate()
            if w.getframerate() != rate:
                raise RuntimeError("mixed sample rates")
            data = w.readframes(w.getnframes())
        frames += [data, bytes(rate)]  # 0.5 s of 16-bit silence
        texts.append(r["ref"])
        total += len(data) / 2 / rate + 0.5
        if total >= seconds:
            break
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"".join(frames))
    return {"file": str(out), "ref": "".join(texts), "sec": total}


def instrument(model, marks: list) -> None:
    import mlx.core as mx

    frontend = model._frontend
    proj = model.model["decoder"].proj

    def timed_frontend(waveforms):
        marks.append(("features0", time.perf_counter()))
        features, lengths = frontend(waveforms)
        mx.eval(features, lengths)
        marks.append(("features1", time.perf_counter()))
        return features, lengths

    class Projection(type(proj)):
        def __call__(self, x):
            out = super().__call__(x)
            mx.eval(out)
            marks.append(("encoded", time.perf_counter()))
            return out

    model._frontend = timed_frontend
    proj.__class__ = Projection


async def run(args) -> int:
    # first: the code under test is the one on PYTHONPATH (s36_asr puts this checkout's in front of the path)
    from yunshu_engine.asr_engine import ASREngine

    print(f"CODE {sys.modules['yunshu_engine'].__file__}", flush=True)
    from s36_asr import edit_distance, normalize_en

    data = Path(args.data)
    sets = {
        name: [json.loads(x) for x in (data / f"{name}.jsonl").read_text().splitlines()]
        for name in ("libri", "zh")
    }
    long_en = json.loads((data / "long.json").read_text())
    engine = ASREngine(args.model)
    await engine.start()
    if args.batch:
        import yunshu_engine.cohere_steps as steps

        steps._BATCH = args.batch
    marks: list = []
    instrument(engine._model, marks)
    failed = 0
    with tempfile.TemporaryDirectory() as tmp, open(args.out, "a") as out:
        longs = [
            ("long-en", "en", {"file": str(data / "long.wav"), **long_en}),
            ("long-zh", "zh", long_zh(sets["zh"], Path(tmp) / "long_zh.wav")),
        ]
        jobs = [
            (name, "zh" if name == "zh" else "en", r)
            for name, rows in sets.items()
            for r in rows[: args.limit]
        ]
        if (data / "ted.jsonl").exists():  # whole talks, their own pauses
            longs += [
                (f"long-ted{i}", "en", r)
                for i, r in enumerate(
                    json.loads(x) for x in (data / "ted.jsonl").read_text().splitlines()
                )
                if r["sec"] > 60
            ]
        for warm in (jobs[0], jobs[-1], *longs):  # kernels and graphs are compiled once
            await engine.transcribe(warm[2]["file"], language=warm[1])
        for name, lang, r in [*jobs, *longs]:
            marks.clear()
            start = time.perf_counter()
            result = await engine.transcribe(r["file"], language=lang, temperature=0.0)
            end = time.perf_counter()
            hyp = result.get("text", "")
            if not hyp.strip():
                print(f"FAIL no text: {r['file']}", flush=True)
                failed = 1
                break
            if lang == "en":
                ref, got = normalize_en(r["ref"]).split(), normalize_en(hyp).split()
            else:
                ref, got = list(plain(r["ref"])), list(plain(hyp))
            record = {
                "set": name,
                "file": r["file"],
                "sec": r["sec"],
                "wall": end - start,
                "chunks": sum(k == "encoded" for k, _ in marks),
                "stages": stages(marks, start, end),
                "errors": edit_distance(ref, got),
                "words": len(ref),
                "hyp": hyp,
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
    await engine.stop()
    if not failed:
        report([json.loads(x) for x in Path(args.out).read_text().splitlines()])
    return failed


def report(records: list[dict]) -> None:
    groups: dict[str, list[dict]] = {}
    for r in records:
        key = r["set"]
        if not key.startswith("long"):
            key += " <=5s" if r["sec"] <= 5 else " 5-12s" if r["sec"] <= 12 else " >12s"
        groups.setdefault(key, []).append(r)
    for key, rows in groups.items():
        sec = sum(r["sec"] for r in rows)
        wall = sum(r["wall"] for r in rows)
        per = {s: sum(r["stages"][s] for r in rows) / wall for s in STAGES}
        rate = sum(r["errors"] for r in rows) / max(1, sum(r["words"] for r in rows))
        print(
            f"RESULT {key}: n={len(rows)} audio={sec:.0f}s wall={wall:.2f}s "
            f"xRT={sec / wall:.1f} mean_ms={1000 * wall / len(rows):.0f} error={100 * rate:.2f}% "
            + " ".join(f"{s}={100 * v:.0f}%" for s, v in per.items()),
            flush=True,
        )


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("data")
    ap.add_argument("out")
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--batch", type=int, default=0, help="windows decoded side by side")
    return asyncio.run(run(ap.parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
