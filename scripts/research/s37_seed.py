"""Whisper's temperature fallback is reproducible (own key per call), and the silence pre-check skips only real silence.

  engine  whisper-large-v3 through ASREngine on a long clip that triggers the fallback: unsliced, sliced, sliced after the
          global random state was perturbed on the MLX thread, and sliced with another seed. The first three must be identical.
  served  a private server beside a Qwen4 victim: the sliced call with the victim decoding must give the same text as the
          engine run; a digitally silent upload for a model that is not loaded returns empty without loading it; the quiet
          Cohere sample clips (peak -33 to -42 dBFS, dropped by the old gate) transcribe.
Usage (device jobs): python s37_seed.py engine --clip C.wav --out T.json | served --clip C.wav --ref T.json --quiet DIR
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import io
import json
import os
import signal
import subprocess
import sys
import time
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "python"))
from yunshu_verify import paths as host  # noqa: E402

MODELS = host.MODELS_PRIMARY
LARGE = "whisper-large-v3-mlx"
QUIET = (
    "en_us-1671__row_000110.wav",
    "en_us-1852__row_000300.wav",
    "ko_kr-1670__row_000138.wav",
    "ko_kr-1679__row_000071.wav",
    "nl_nl-1937__row_000351.wav",
)


def sha(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()[:10]


async def engine_mode(clip: str, out: Path) -> int:
    import mlx.core as mx

    from yunshu_engine.asr_engine import ASREngine
    from yunshu_engine.mlx_executor import get_mlx_executor

    eng = ASREngine(str(MODELS / LARGE))
    await eng.start()
    loop = asyncio.get_running_loop()

    async def run(tag: str, slice_ms: int, seed=None, perturb=False):
        os.environ["YUNSHU_AUX_SLICE_MS"] = str(slice_ms)
        if (
            perturb
        ):  # what other engines on the MLX thread do to the global state between slices
            await loop.run_in_executor(
                get_mlx_executor(),
                lambda: (mx.random.seed(999), mx.random.normal((64,)).sum().item()),
            )
        kw = {} if seed is None else {"seed": seed}
        t0 = time.perf_counter()
        r = await eng.transcribe(clip, language="en", **kw)
        temps = sorted({round(s.get("temperature", 0.0), 1) for s in r["segments"]})
        rec = {
            "run": tag,
            "sha": sha(r["text"]),
            "chars": len(r["text"]),
            "temps": temps,
            "wall_s": round(time.perf_counter() - t0, 1),
        }
        print(json.dumps(rec), flush=True)
        return r["text"], rec

    a, ra = await run("unsliced", 0)
    b, rb = await run("sliced", 40)
    c, rc = await run("sliced, global RNG perturbed", 40, perturb=True)
    d, rd = await run("sliced, seed 1", 40, seed=1)
    await eng.stop()
    out.write_text(json.dumps({"text": b, "sha": sha(b), "temps": rb["temps"]}))
    fell_back = any(t > 0 for t in rb["temps"])
    ok = a == b == c and fell_back
    print(
        json.dumps(
            {
                "identical_unsliced_sliced_perturbed": a == b == c,
                "fallback_triggered": fell_back,
                "seed1_differs": d != b,
            }
        ),
        flush=True,
    )
    return 0 if ok else 1


def _silent_wav(seconds=2.0, sr=16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(b"\x00\x00" * int(seconds * sr))
    return buf.getvalue()


def served_mode(clip: Path, ref: Path, quiet: Path, work: Path, port: int) -> int:
    import s28_ab
    import s28_coexist as sc

    s28_ab.PY = str(HERE.parents[1] / ".venv/bin/python")
    work.mkdir(parents=True, exist_ok=True)
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("ANTHROPIC_", "OPENAI_", "YUNSHU_"))
    }
    env.update(
        PYTHONPATH=str(HERE.parents[1] / "python"),
        HF_HUB_OFFLINE="1",
        NO_PROXY="127.0.0.1",
    )
    log = work / "server.log"
    with log.open("wb") as lf:
        proc = subprocess.Popen(
            s28_ab.serve_cmd(port, ["YUNSHU_AUX_SLICE_MS=40"]),
            stdout=lf,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
            cwd=str(HERE.parents[1]),
        )
    bad = 0

    def emit(rec: dict) -> None:
        nonlocal bad
        bad += not rec.get("ok", True)
        print(json.dumps(rec, ensure_ascii=False), flush=True)

    try:
        url = f"http://127.0.0.1:{port}"
        s28_ab.wait_ready(url, proc, 600)
        prod = sc.Prod(base=url, key_file=None)
        nano = "cohere-transcribe-2.0-nano"

        def post(model, path_or_bytes, name="a.wav", **data):
            blob = (
                path_or_bytes
                if isinstance(path_or_bytes, bytes)
                else Path(path_or_bytes).read_bytes()
            )
            return prod.http.post(
                "/v1/audio/transcriptions",
                data={"model": model, **data},
                files={"file": (name, blob, "audio/wav")},
                timeout=900,
            )

        r = post(nano, _silent_wav(), response_format="verbose_json")
        loaded = "ASR engine loaded" in log.read_text(
            errors="ignore"
        ) and nano in log.read_text(errors="ignore")
        emit(
            {
                "check": "digital silence, model not loaded",
                "status": r.status_code,
                "text": r.json().get("text"),
                "model_loaded": loaded,
                "ok": r.status_code == 200
                and r.json().get("text") == ""
                and not loaded,
            }
        )
        samples = {
            s["audio"].split("/")[-1]: s
            for s in json.loads((quiet / "samples.json").read_text())["samples"]
        }
        for name in QUIET:
            s = samples[name]
            r = post(nano, quiet / "audio" / name, name=name, language=s["language"])
            text = r.json().get("text", "") if r.status_code == 200 else ""
            ref_text = s["outputs"]["verbatim"]["transcript"]
            emit(
                {
                    "check": f"quiet clip {name}",
                    "status": r.status_code,
                    "chars": len(text),
                    "equals_reference": text == ref_text,
                    "ok": r.status_code == 200 and len(text) > 0,
                }
            )
        prod.http.post(
            "/v1/chat/completions",
            json={
                "model": sc.LLM_MODEL,
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 4,
            },
            timeout=900,
        ).raise_for_status()
        post(
            LARGE, quiet / "audio" / QUIET[0], language="en"
        )  # load the model before the victim starts
        alone = (
            post(LARGE, clip, language="en").json().get("text", "")
        )  # sliced, nothing else decoding
        want = {"text": alone, "sha": sha(alone)}
        if ref.is_file():  # the engine run's text (unsliced / sliced in-process) must be the same one over HTTP
            emit(
                {
                    "check": "served alone == engine run",
                    "ok": json.loads(ref.read_text())["text"] == alone,
                }
            )
        v = sc.Victim(prod)
        v.start()
        t0 = time.monotonic()
        while time.monotonic() - t0 < 120 and not v.times:
            time.sleep(0.2)
        time.sleep(3)
        n0 = len(v.times)
        r = post(LARGE, clip, language="en")
        tokens_during = len(v.times) - n0
        v.stop()
        text = r.json().get("text", "") if r.status_code == 200 else ""
        emit(
            {
                "check": "sliced with a Qwen4 victim decoding",
                "status": r.status_code,
                "sha": sha(text),
                "ref_sha": want["sha"],
                "victim_chunks_during": tokens_during,
                "ok": r.status_code == 200
                and text == want["text"]
                and tokens_during > 0,
            }
        )
        return 1 if bad else 0
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        with contextlib.suppress(Exception):
            proc.wait(30)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["engine", "served"])
    ap.add_argument("--clip", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--ref", default="")
    ap.add_argument("--quiet", default="")
    ap.add_argument("--work", default="")
    ap.add_argument("--port", type=int, default=18996)
    a = ap.parse_args(argv)
    if a.mode == "engine":
        return asyncio.run(engine_mode(a.clip, Path(a.out)))
    return served_mode(Path(a.clip), Path(a.ref), Path(a.quiet), Path(a.work), a.port)


if __name__ == "__main__":
    raise SystemExit(main())
