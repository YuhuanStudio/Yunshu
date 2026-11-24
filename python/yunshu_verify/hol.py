"""MS-137: the head-of-line probe (exec S0). Does a request of another modality stall a running LLM stream?

One server holds the 27B and one model of each other modality (Z-Image, TTS, reranker, ASR). A long streamed chat decode runs; a few seconds in, ONE
interfering request is sent (a 1024^2 image, 512^2 image, TTS of a sentence, a 32-document rerank, 30 s of ASR) and the stream's inter-chunk gaps
are recorded with the interferer's own wall time. Every GPU request goes through the one MLX thread, so a closure that does not yield shows up as
one gap as long as the request itself. The numbers decide where step splitting and the scheduler quantum bound are needed (THREEPATH).

Also: Z-Image seconds per denoising step at 512^2 and 1024^2 (wall of an otherwise idle request / steps; VAE decode and text encode included).

    yunshu-verify hol-probe [--priority -1]     # one gpuq job; result JSON under <results>/hol/
"""

from __future__ import annotations

import json
import math
import statistics
import struct
import threading
import time
import wave
from io import BytesIO
from pathlib import Path

CHAT_TOKENS = 1500  # a stream that outlasts the longest interferer
FIRE_AFTER_S = 3.0  # the interferer starts once the stream is decoding steadily
TAIL_S = 5.0  # gaps ending this long after the interferer returned still count (a stall that ends when the closure ends)
REPS = 3
STEPS = 8
RERANK_DOCS = 32
ASR_SECONDS = 30
INTERFERERS = ("image_1024", "image_512", "tts", "rerank_32", "asr_30s")
MODEL_IDS = {
    "image": "z-image-turbo-mlx-4bit",
    "tts": "qwen3-tts-1.7b-voicedesign-bf16",
    "rerank": "qwen3-reranker-0.6b-4bit",
    "asr": "qwen3-asr-1.7b-bf16",
}


def gaps(times: list[float]) -> list[tuple[float, float]]:
    """(end time, gap seconds) of each consecutive pair of chunk arrival times."""
    return [(b, b - a) for a, b in zip(times, times[1:], strict=False)]


def window_stats(times: list[float], start: float, end: float, tail: float = TAIL_S) -> dict:
    """The largest inter-chunk gap whose end falls inside [start, end + tail], and the median gap of the chunks outside it (the stream's own rhythm)."""
    g = gaps(times)
    inside = [d for t, d in g if start <= t <= end + tail]
    outside = [d for t, d in g if t < start or t > end + tail]
    return {
        "max_gap_s": max(inside) if inside else None,
        "n_inside": len(inside),
        "median_outside_s": statistics.median(outside) if outside else None,
        "max_outside_s": max(outside) if outside else None,
        "stream_chunks": len(times),
    }


def stall_factor(stats: dict) -> float | None:
    """How many typical chunk gaps the worst gap inside the interferer's window is (None without both numbers)."""
    m, o = stats.get("max_gap_s"), stats.get("median_outside_s")
    return round(m / o, 1) if m and o else None


def summarize(runs: list[dict]) -> dict:
    """Over the repetitions of one scenario: the worst max gap, the median of the max gaps, the interferer's wall time, and the fraction of it the stream was stalled."""
    mx = [r["max_gap_s"] for r in runs if r.get("max_gap_s") is not None]
    wall = [r["interferer_s"] for r in runs if r.get("interferer_s") is not None]
    return {
        "reps": len(runs),
        "worst_gap_s": max(mx) if mx else None,
        "median_gap_s": statistics.median(mx) if mx else None,
        "interferer_wall_s": statistics.median(wall) if wall else None,
        "stalled_share": round(max(mx) / statistics.median(wall), 2) if mx and wall and statistics.median(wall) > 0 else None,
        "median_outside_s": statistics.median([r["median_outside_s"] for r in runs if r.get("median_outside_s")] or [math.nan]),
    }


def wav_30s(seconds: int = ASR_SECONDS, rate: int = 16000) -> bytes:
    """A mono 16-bit WAV of ``seconds`` of two mixed tones (the transcript is not judged: the probe loads the ASR engine for its whole duration)."""
    n = seconds * rate
    frames = b"".join(struct.pack("<h", int(6000 * math.sin(2 * math.pi * 220 * i / rate) + 4000 * math.sin(2 * math.pi * 330 * i / rate))) for i in range(n))
    buf = BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(frames)
    return buf.getvalue()


def stream_chat(client, model: str, times: list[float], stop: threading.Event, max_tokens: int = CHAT_TOKENS) -> int:
    """One streamed chat decode; the perf_counter of every content chunk goes into ``times``. Returns the chunk count."""
    body = {"model": model, "stream": True, "max_tokens": max_tokens, "temperature": 0,
            "messages": [{"role": "user", "content": "Write a very long, detailed story about a lighthouse keeper. Do not stop early."}]}  # fmt: skip
    with client.stream("POST", "/v1/chat/completions", json=body, timeout=600) as r:
        if r.status_code != 200:
            raise RuntimeError(f"stream -> {r.status_code}")
        for line in r.iter_lines():
            if not line.startswith("data:") or line.strip() == "data: [DONE]":
                continue
            try:
                ev = json.loads(line[5:])
            except ValueError:
                continue
            delta = (ev.get("choices") or [{}])[0].get("delta") or {}
            if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                times.append(time.perf_counter())
            if stop.is_set():
                break
    return len(times)


def interfere(client, kind: str, ids: dict, wav: bytes) -> None:
    """One request of the named kind; raises when it does not answer 200 (a probe that never stressed anything is not a result)."""
    if kind.startswith("image"):
        size = "1024x1024" if kind == "image_1024" else "512x512"
        r = client.post("/v1/images/generations", json={"model": ids["image"], "prompt": "a red lighthouse on a cliff at dusk", "size": size,
                        "num_inference_steps": STEPS, "seed": 7, "response_format": "b64_json"}, timeout=900)  # fmt: skip
    elif kind == "tts":
        r = client.post("/v1/audio/speech", json={"model": ids["tts"], "input": "The quick brown fox jumps over the lazy dog near the old stone bridge.", "response_format": "wav"}, timeout=900)  # fmt: skip
    elif kind == "rerank_32":
        docs = [f"Document {i}: " + "the lighthouse keeper climbed the stairs and lit the lamp. " * 6 for i in range(RERANK_DOCS)]
        r = client.post("/v1/rerank", json={"model": ids["rerank"], "query": "who lit the lamp", "documents": docs}, timeout=900)
    elif kind == "asr_30s":
        r = client.post("/v1/audio/transcriptions", data={"model": ids["asr"], "response_format": "json"}, files={"file": ("tone.wav", wav, "audio/wav")}, timeout=900)  # fmt: skip
    else:
        raise ValueError(kind)
    if r.status_code != 200:
        raise RuntimeError(f"{kind} -> {r.status_code}: {r.text[:200]}")


def run_scenario(client, chat_model: str, kind: str | None, ids: dict, wav: bytes) -> dict:
    """One stream with one interferer fired FIRE_AFTER_S into it (None: the stream alone). The record of its gaps against the interferer's window."""
    times: list[float] = []
    stop = threading.Event()
    box: dict = {}

    def chat():
        try:
            stream_chat(client, chat_model, times, stop)
        except Exception as e:  # noqa: BLE001
            box["chat_error"] = repr(e)

    th = threading.Thread(target=chat, daemon=True)
    th.start()
    while len(times) < 20 and th.is_alive():
        time.sleep(0.05)  # steady decoding first
    time.sleep(FIRE_AFTER_S)
    t0 = time.perf_counter()
    if kind:
        try:
            interfere(client, kind, ids, wav)
        except Exception as e:  # noqa: BLE001
            box["interferer_error"] = repr(e)
    t1 = time.perf_counter()
    n_at_return = len(times)
    deadline = time.monotonic() + 3 * TAIL_S
    while len(times) < n_at_return + 10 and th.is_alive() and time.monotonic() < deadline:
        time.sleep(0.05)  # the stream's chunks after the interferer returned
    stop.set()
    th.join(30)
    out = window_stats(times, t0, t1) if kind else window_stats(times, 1e18, 1e18)
    out |= {"kind": kind or "none", "interferer_s": round(t1 - t0, 3) if kind else None, **box}
    out["stall_factor"] = stall_factor(out)
    return out


def image_step_times(client, ids: dict) -> dict:
    """Seconds per denoising step of an otherwise idle Z-Image request at 512^2 and 1024^2 (wall / steps; text encode and VAE included)."""
    res = {}
    for size in ("512x512", "1024x1024"):
        walls = []
        for _ in range(REPS + 1):  # the first is a warm-up
            t = time.perf_counter()
            interfere(client, "image_1024" if size.startswith("1024") else "image_512", ids, b"")
            walls.append(time.perf_counter() - t)
        w = walls[1:]
        res[size] = {"wall_s": round(statistics.median(w), 3), "per_step_s": round(statistics.median(w) / STEPS, 3), "walls": [round(x, 3) for x in w]}
    return res


def served_ids(client, links: dict[str, Path]) -> dict:
    """The served id of each linked checkpoint directory (by directory name), keyed like MODEL_IDS."""
    served = [m["id"] for m in client.get("/v1/models").json()["data"]]

    def pick(name: str) -> str:
        return next((i for i in served if i == name or i.endswith("/" + name)), name)

    return {name: pick(name) for name in links}


def worker(out: Path, models_dir: str | None = None, log_dir: Path | None = None) -> dict:
    """The job: start the multi-model server, warm every engine once, measure the baseline and the five interferers, write ``out``."""
    import tempfile

    from . import session
    from .target import Server

    entry = session.catalog_entry("qwen3.8-27b-oq4e-mtp")
    dirs = session.model_dirs(models_dir)
    root = Path(tempfile.mkdtemp(prefix="verify-hol-", dir=log_dir or None))
    extra = list(MODEL_IDS.values())
    root, links = session.build_models_dir(entry, extra, dirs, root)
    primary = session.resolve_model_dir(entry, dirs)
    srv = Server(primary, session.SESSION_ENV, (log_dir or Path(tempfile.gettempdir())) / "hol-probe.log", models_dir=root)
    try:
        srv.wait_ready()
        c = srv.client()
        by_name = served_ids(c, links)
        ids = {kind: by_name[session.resolve_model_dir(session.catalog_entry(mid), dirs).name] for kind, mid in MODEL_IDS.items()}
        chat = by_name[primary.name]
        wav = wav_30s()
        for name in dict.fromkeys(ids.values()):  # a multi-model server serves only what was loaded: load each interferer's model first (the tts request got 503 "not loaded")
            r = c.post("/v1/models/load", json={"model": name}, timeout=900)
            if r.status_code != 200:
                raise RuntimeError(f"POST /v1/models/load {name} -> {r.status_code}: {r.text[:200]}")
        for kind in INTERFERERS:  # warm: the first request of each engine loads it, and a load is not what is being measured
            interfere(c, kind, ids, wav)
        res = {"chat_model": chat, "steps": STEPS, "image_step": image_step_times(c, ids), "baseline": [run_scenario(c, chat, None, ids, wav)], "scenarios": {}}
        for kind in INTERFERERS:
            runs = [run_scenario(c, chat, kind, ids, wav) for _ in range(REPS)]
            res["scenarios"][kind] = {"summary": summarize(runs), "runs": runs}
        bad = [f"{k}: {r['interferer_error']}" for k, v in res["scenarios"].items() for r in v["runs"] if r.get("interferer_error")]
        bad += [f"{k}: {r['chat_error']}" for k, v in res["scenarios"].items() for r in v["runs"] if r.get("chat_error")]
        res["failures"] = bad
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1))
        return res
    finally:
        srv.stop()


def describe(res: dict) -> str:
    b = res["baseline"][0]
    lines = [f"27B stream alone: median chunk gap {b.get('median_outside_s', 0) * 1000:.1f} ms, worst {((b.get('max_outside_s') or 0) * 1000):.1f} ms"]
    for k, v in res["scenarios"].items():
        if not isinstance(v, dict):  # the lane stamps (device, execution_device, remote_host) ride in the same dicts
            continue
        s = v["summary"]
        lines.append(f"{k:11s} interferer {s['interferer_wall_s']}s -> worst stream gap {s['worst_gap_s']}s (median {s['median_gap_s']}s, stalled share {s['stalled_share']})")
    for size, v in res["image_step"].items():
        if not isinstance(v, dict):
            continue
        lines.append(f"z-image {size}: {v['per_step_s']} s/step ({v['wall_s']} s per {res['steps']} steps)")
    lines += [f"FAILED {f}" for f in res.get("failures", [])]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--models-dir")
    a = ap.parse_args(argv)
    res = worker(a.out, a.models_dir, a.out.parent)
    print(describe(res), flush=True)
    return 1 if res["failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
