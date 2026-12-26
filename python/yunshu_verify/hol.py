"""MS-137: the head-of-line probe (exec S0). Does a request of another modality stall a running LLM stream?

One server holds the 27B and one model of each other modality (Z-Image, Kokoro TTS, reranker, ASR). A long streamed chat decode runs; a few seconds in,
interfering requests are sent (a 1024^2 image, 512^2 image, TTS, a 32-document rerank, 30 s of ASR, a 32K-token uncached prefill, and all of image / TTS /
rerank / prefill at once) and the stream's inter-chunk gaps (p50 / p99 / max inside the interferers' window) are recorded with each interferer's own
latency. Every GPU request goes through the one MLX thread, so a closure that does not yield shows up as one gap as long as the request itself.

Fail closed: a scenario FAILS when its worst gap exceeds ``Hol.TARGET_GAP_S``, when the stream ended before the interferers returned (nothing was
stressed), when an interferer did not answer 200, when a 32K prefill was not ~32K uncached tokens, or when an output under load differs from the
same request idle (seeded PNG, TTS audio, rerank scores, the stream's own text prefix). Z-Image seconds per step and the fixed encode / VAE cost come from
idle requests at 1 and N steps.

The target comes from THREEPATH DESIGN 4.5: the bound on a stream's gap is the longest non-AR quantum plus one decode round, and AR rows already
tolerate a 2-3 s prefill atom, so no other modality may hold the MLX thread longer than that.

    yunshu-verify hol-probe [--priority -1]     # one gpuq job; result JSON under <results>/hol/
"""

from __future__ import annotations

import base64
import json
import math
import statistics
import struct
import threading
import time
import wave
from io import BytesIO
from pathlib import Path
from typing import Any

CHAT_TOKENS = (
    3000  # a stream that outlasts the longest single interferer (~40 s at 70 tok/s)
)
FIRE_AFTER_S = 3.0  # the interferer starts once the stream is decoding steadily
TAIL_S = 5.0  # gaps ending this long after the interferer returned still count (a stall that ends when the closure ends)
REPS = 3
STEPS = 8
RERANK_DOCS = 32
ASR_SECONDS = 30
INTERFERERS = ("image_1024", "image_512", "tts", "rerank_32", "asr_30s", "prefill_32k")
MIXED = ("image_1024", "tts", "rerank_32", "prefill_32k")  # fired at the same instant
MODEL_IDS = {
    "image": "z-image-turbo-mflux-4bit",
    "tts": "kokoro-82m-bf16",
    "rerank": "qwen3-reranker-0.6b-4bit",
    "asr": "qwen3-asr-1.7b-bf16",
}


class Hol:
    """The probe's fixed shape and its pass line (a namespace, not engine tuning knobs)."""

    TARGET_GAP_S = 3.0  # THREEPATH DESIGN 4.5: longest non-AR quantum + one decode round; AR already tolerates a 2-3 s prefill atom
    PREFILL_TOKENS = 32768
    PREFILL_MIN_TOKENS = 30000  # the prompt the server counted must be at least this
    PREFILL_MAX_CACHED = 2048  # ... and at most this many of them may come from the prefix cache (a chat template header)
    STREAM_TOKENS = {
        "mixed": 6000,
        "prefill_32k": 6000,
    }  # a 32K prefill costs ~30 s of the stream's time
    TEXT_PREFIX_CHARS = (
        2000  # the stream's text must equal the stream alone, to this many characters
    )
    TAIL_CHUNKS = 20  # the stream must still deliver this many chunks after the last interferer returned
    STREAM_READ_TIMEOUT_S = 180.0  # a stream that delivers nothing for this long is a finding (the head-of-line defect itself), not something to wait out
    STREAM_JOIN_S = 420.0  # a stream still running this long after the interferers returned (gpuq's no-output watchdog is 600 s)
    INTERFERER_JOIN_S = 420.0
    HEARTBEAT_S = 30.0
    LOG_EXCERPT_LINES = 40
    TTS_TEXT = (
        "The quick brown fox jumps over the lazy dog near the old stone bridge. " * 4
    )


def beat(msg: str) -> None:
    """One heartbeat line on stdout (gpuq kills a job silent for 10 minutes; a probe is minutes of waiting by design)."""
    print(f"[hol {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def log_excerpt(path, n: int = Hol.LOG_EXCERPT_LINES) -> list[str]:
    """The last ``n`` server log lines that are not the console's status polling."""
    try:
        lines = Path(path).read_text(errors="replace").splitlines()
    except OSError as e:
        return [f"(server log unreadable: {e})"]
    return [ln[:300] for ln in lines if "/v1/yunshu/" not in ln][-n:]


def gaps(times: list[float]) -> list[tuple[float, float]]:
    """(end time, gap seconds) of each consecutive pair of chunk arrival times."""
    return [(b, b - a) for a, b in zip(times, times[1:], strict=False)]


def percentile(xs: list[float], q: float) -> float | None:
    """Nearest-rank percentile (q in 0..100) of ``xs``; None when empty."""
    if not xs:
        return None
    ys = sorted(xs)
    return ys[min(len(ys) - 1, max(0, math.ceil(q / 100 * len(ys)) - 1))]


def window_stats(
    times: list[float], start: float, end: float, tail: float = TAIL_S
) -> dict:
    """The inter-chunk gaps whose end falls inside [start, end + tail] (max / p50 / p99) and the median gap of the chunks outside it (the stream's own rhythm)."""
    g = gaps(times)
    inside = [d for t, d in g if start <= t <= end + tail]
    outside = [d for t, d in g if t < start or t > end + tail]
    return {
        "max_gap_s": max(inside) if inside else None,
        "p50_gap_s": percentile(inside, 50),
        "p99_gap_s": percentile(inside, 99),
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
    """Over the repetitions of one scenario: the worst max gap, the median of the max gaps, p99, the slowest interferer's median wall time, and the share of it the stream was stalled."""
    mx = [r["max_gap_s"] for r in runs if r.get("max_gap_s") is not None]
    p99 = [r["p99_gap_s"] for r in runs if r.get("p99_gap_s") is not None]
    wall = [r["interferer_s"] for r in runs if r.get("interferer_s") is not None]
    return {
        "reps": len(runs),
        "worst_gap_s": max(mx) if mx else None,
        "median_gap_s": statistics.median(mx) if mx else None,
        "p99_gap_s": max(p99) if p99 else None,
        "interferer_wall_s": statistics.median(wall) if wall else None,
        "stalled_share": round(max(mx) / statistics.median(wall), 2)
        if mx and wall and statistics.median(wall) > 0
        else None,
        "median_outside_s": statistics.median(
            [r["median_outside_s"] for r in runs if r.get("median_outside_s")]
            or [math.nan]
        ),
    }


def verdict(res: dict, target: float = Hol.TARGET_GAP_S) -> list[str]:
    """The reasons the result is not a pass (empty: PASS). A scenario with no measured gap is a failure, not a quiet zero."""
    bad = list(res.get("failures", []))
    for kind, v in res.get("scenarios", {}).items():
        if not isinstance(
            v, dict
        ):  # the lane stamps (device, remote_host) ride in the same dicts
            continue
        worst = v["summary"].get("worst_gap_s")
        if worst is None:
            bad.append(
                f"{kind}: no stream gap was measured inside the interferer window"
            )
        elif worst > target:
            bad.append(
                f"{kind}: worst stream gap {worst:.2f} s > target {target:.1f} s"
            )
    return bad


def wav_30s(seconds: int = ASR_SECONDS, rate: int = 16000) -> bytes:
    """A mono 16-bit WAV of ``seconds`` of two mixed tones (the transcript is not judged: the probe loads the ASR engine for its whole duration)."""
    n = seconds * rate
    frames = b"".join(
        struct.pack(
            "<h",
            int(
                6000 * math.sin(2 * math.pi * 220 * i / rate)
                + 4000 * math.sin(2 * math.pi * 330 * i / rate)
            ),
        )
        for i in range(n)
    )
    buf = BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(frames)
    return buf.getvalue()


def prefill_text(tokenizer, nonce: str, n_tokens: int = Hol.PREFILL_TOKENS) -> str:
    """A prompt of about ``n_tokens`` tokens (per ``tokenizer.encode``) that no earlier prompt shares a prefix with: the nonce leads, the body is seeded words."""
    import random

    rng = random.Random(nonce)
    words = [
        f"{rng.choice('abcdefghijklmnopqrstuvwxyz')}{rng.randrange(10**6)}"
        for _ in range(n_tokens)
    ]  # >= 1 token per word, ~3 in practice
    lo, hi = 1, len(words)
    while lo < hi:  # the smallest word count reaching n_tokens
        mid = (lo + hi) // 2
        if len(tokenizer.encode(f"[{nonce}] " + " ".join(words[:mid]))) >= n_tokens:
            hi = mid
        else:
            lo = mid + 1
    return f"[{nonce}] " + " ".join(words[:lo]) + "\n\nAnswer with the single word OK."


def stream_chat(client, model: str, rec: dict, max_tokens: int = CHAT_TOKENS) -> None:
    """One streamed chat decode to its length cap; the perf_counter of every content chunk goes into ``rec['times']``, the text into ``rec['text']``."""
    body = {"model": model, "stream": True, "max_tokens": max_tokens, "temperature": 0,
            "messages": [{"role": "user", "content": "Write a very long, detailed story about a lighthouse keeper. Do not stop early."}]}  # fmt: skip
    times, text = rec.setdefault("times", []), []
    with client.stream(
        "POST", "/v1/chat/completions", json=body, timeout=Hol.STREAM_READ_TIMEOUT_S
    ) as r:
        if r.status_code != 200:
            raise RuntimeError(f"stream -> {r.status_code}")
        for line in r.iter_lines():
            if not line.startswith("data:") or line.strip() == "data: [DONE]":
                continue
            try:
                ev = json.loads(line[5:])
            except ValueError:
                continue
            ch = (ev.get("choices") or [{}])[0]
            delta = ch.get("delta") or {}
            piece = (
                delta.get("content")
                or delta.get("reasoning_content")
                or delta.get("reasoning")
            )
            if piece:
                times.append(time.perf_counter())
                text.append(piece)
                if len(times) == 1:
                    beat(f"stream first chunk (model {model})")
            if ch.get("finish_reason"):
                rec["finish_reason"] = ch["finish_reason"]
    rec["text"] = "".join(text)


def sha(b: bytes | str) -> str:
    import hashlib

    return hashlib.sha256(b.encode() if isinstance(b, str) else b).hexdigest()[:16]


def tts_signature(content: bytes) -> str:
    """What a TTS reply must reproduce under load: sample rate, channels and frame count. The samples themselves are not
    reproducible (the vocoder's source module draws noise: the same request differs byte for byte even on an idle server)."""
    with wave.open(BytesIO(content)) as w:
        return f"wav {w.getframerate()} Hz x{w.getnchannels()} {w.getnframes()} frames"


def interfere(
    client,
    kind: str,
    ids: dict,
    wav: bytes,
    prompt: str | None = None,
    steps: int = STEPS,
) -> dict:
    """One request of the named kind; raises when it does not answer 200 (a probe that never stressed anything is not a result).
    Returns its latency and ``digest`` (the output the same request must reproduce under load; None for prefill, whose prompt is unique)."""
    t0 = time.perf_counter()
    digest = extra = None
    if kind.startswith("image"):
        size = "1024x1024" if kind == "image_1024" else "512x512"
        r = client.post("/v1/images/generations", json={"model": ids["image"], "prompt": "a red lighthouse on a cliff at dusk", "size": size,
                        "num_inference_steps": steps, "seed": 7, "response_format": "b64_json"}, timeout=900)  # fmt: skip
    elif kind == "tts":
        r = client.post(
            "/v1/audio/speech",
            json={"model": ids["tts"], "input": Hol.TTS_TEXT, "response_format": "wav"},
            timeout=900,
        )
    elif kind == "rerank_32":
        docs = [
            f"Document {i}: "
            + "the lighthouse keeper climbed the stairs and lit the lamp. " * 6
            for i in range(RERANK_DOCS)
        ]
        r = client.post(
            "/v1/rerank",
            json={
                "model": ids["rerank"],
                "query": "who lit the lamp",
                "documents": docs,
            },
            timeout=900,
        )
    elif kind == "asr_30s":
        r = client.post("/v1/audio/transcriptions", data={"model": ids["asr"], "response_format": "json"}, files={"file": ("tone.wav", wav, "audio/wav")}, timeout=900)  # fmt: skip
    elif kind == "prefill_32k":
        if prompt is None:
            raise ValueError("prefill_32k needs a prompt")
        r = client.post("/v1/chat/completions", json={"model": ids["chat"], "max_tokens": 2, "temperature": 0, "messages": [{"role": "user", "content": prompt}]}, timeout=900)  # fmt: skip
    else:
        raise ValueError(kind)
    latency = time.perf_counter() - t0
    beat(f"{kind} -> {r.status_code} in {latency:.2f} s")
    if r.status_code != 200:
        raise RuntimeError(f"{kind} -> {r.status_code}: {r.text[:200]}")
    if kind.startswith("image"):
        digest = sha(base64.b64decode(r.json()["data"][0]["b64_json"]))
    elif kind == "tts":
        digest = tts_signature(r.content)
    elif kind == "rerank_32":
        digest = sha(
            json.dumps(
                [
                    (x.get("index"), round(x.get("relevance_score", 0), 5))
                    for x in r.json()["results"]
                ]
            )
        )
    elif kind == "prefill_32k":
        u = r.json().get("usage") or {}
        extra = {
            "prompt_tokens": u.get("prompt_tokens"),
            "cached_tokens": (u.get("prompt_tokens_details") or {}).get(
                "cached_tokens", 0
            ),
        }
    return {
        "kind": kind,
        "latency_s": round(latency, 3),
        "digest": digest,
        **({"usage": extra} if extra else {}),
    }


def check_prefill(rec: dict) -> str | None:
    """Why this prefill interferer did not stress a 32K uncached prefill (None: it did)."""
    u = rec.get("usage") or {}
    n, cached = u.get("prompt_tokens") or 0, u.get("cached_tokens") or 0
    if n < Hol.PREFILL_MIN_TOKENS:
        return f"prefill_32k counted {n} prompt tokens (< {Hol.PREFILL_MIN_TOKENS})"
    if cached > Hol.PREFILL_MAX_CACHED:
        return f"prefill_32k hit the prefix cache for {cached} of {n} tokens"
    return None


def run_scenario(
    client, chat_model: str, name: str, kinds: tuple[str, ...], ctx: dict
) -> dict:
    """One stream run to its length cap, with the ``kinds`` interferers all fired FIRE_AFTER_S into it at the same instant (empty: the stream alone).
    The record of the stream's gaps against the interferers' window, each interferer's latency and output digest, and what makes it not a pass."""
    rec: dict = {"times": []}
    box: dict = {}

    def chat():
        try:
            stream_chat(
                client, chat_model, rec, Hol.STREAM_TOKENS.get(name, CHAT_TOKENS)
            )
        except Exception as e:  # noqa: BLE001
            box["chat_error"] = repr(e)

    prompts = {
        k: prefill_text(ctx["tokenizer"], f"{name}-{time.time_ns()}")
        for k in kinds
        if k == "prefill_32k"
    }  # built before anything is timed
    th = threading.Thread(target=chat, daemon=True)
    th.start()
    times = rec["times"]
    while len(times) < 20 and th.is_alive():
        time.sleep(0.05)  # steady decoding first
    time.sleep(FIRE_AFTER_S)
    t0 = time.perf_counter()
    beat(
        f"{name}: firing {list(kinds) or 'nothing (stream alone)'} after {len(times)} chunks"
    )
    results: dict[str, dict] = {}

    def fire(kind: str):
        try:
            results[kind] = interfere(
                client, kind, ctx["ids"], ctx["wav"], prompts.get(kind)
            )
        except Exception as e:  # noqa: BLE001
            results[kind] = {"kind": kind, "error": repr(e)}

    ths = [threading.Thread(target=fire, args=(k,), daemon=True) for k in kinds]
    for t in ths:
        t.start()
    waited = time.perf_counter()
    for t in ths:
        while t.is_alive() and time.perf_counter() - waited < Hol.INTERFERER_JOIN_S:
            t.join(Hol.HEARTBEAT_S)
            beat(f"{name}: waiting on interferers, stream chunks {len(times)}")
    t1 = time.perf_counter()
    n_at_return = len(times)
    hung: list[str] = []
    for t, k in zip(ths, kinds, strict=False):
        if t.is_alive():
            hung.append(f"{name}/{k}: no answer after {Hol.INTERFERER_JOIN_S:.0f} s")
    waited = time.perf_counter()
    while th.is_alive() and time.perf_counter() - waited < Hol.STREAM_JOIN_S:
        th.join(Hol.HEARTBEAT_S)
        beat(f"{name}: stream at {len(times)} chunks")
    if th.is_alive():
        hung.append(
            f"{name}: stream still running {Hol.STREAM_JOIN_S:.0f} s after the interferers returned ({len(times)} chunks, last {time.perf_counter() - times[-1] if times else -1:.0f} s ago)"
        )
    out = window_stats(times, t0, t1) if kinds else window_stats(times, 1e18, 1e18)
    out |= {
        "scenario": name,
        "kinds": list(kinds),
        "interferer_s": round(t1 - t0, 3) if kinds else None,
        "requests": list(results.values()),
        **box,
    }
    out["stall_factor"] = stall_factor(out)
    out["finish_reason"] = rec.get("finish_reason")
    out["text_sha"] = sha(rec.get("text", "")[: Hol.TEXT_PREFIX_CHARS])
    out["text_chars"] = len(rec.get("text", ""))
    bad: list[str] = []
    if "chat_error" in box:
        bad.append(f"{name}: stream error {box['chat_error']}")
    elif rec.get("finish_reason") != "length":
        bad.append(
            f"{name}: stream finished with {rec.get('finish_reason')!r}, not its length cap"
        )
    if kinds and len(times) - n_at_return < Hol.TAIL_CHUNKS:
        bad.append(
            f"{name}: stream delivered only {len(times) - n_at_return} chunks after the interferers returned (it must outlast them)"
        )
    for r in results.values():
        if "error" in r:
            bad.append(f"{name}/{r['kind']}: {r['error']}")
        elif r["kind"] == "prefill_32k" and (why := check_prefill(r)):
            bad.append(f"{name}: {why}")
        elif r.get("digest") and ctx["idle_digest"].get(r["kind"]) not in (
            None,
            r["digest"],
        ):
            bad.append(
                f"{name}/{r['kind']}: output {r['digest']} differs from the idle output {ctx['idle_digest'][r['kind']]}"
            )
    if kinds and ctx.get("stream_text_sha") not in (None, out["text_sha"]):
        bad.append(f"{name}: stream text under load differs from the stream alone")
    if hung:
        bad += [f"HUNG {h}" for h in hung]
        out["server_log_excerpt"] = (
            log_excerpt(ctx["server_log"]) if ctx.get("server_log") else []
        )
    out["failures"] = bad
    beat(
        f"{name}: done, max gap {out.get('max_gap_s')}, interferers {out['interferer_s']} s, {'FAIL ' + str(bad) if bad else 'ok'}"
    )
    return out


def image_step_times(client, ids: dict) -> dict:
    """Z-Image idle request walls at 1 and STEPS steps at 512^2 and 1024^2: seconds per denoising step = (wall_N - wall_1) / (N - 1), and the fixed cost
    (text encode + VAE decode + PNG) = wall_1 - one step. The PNG digest of the N-step request is the idle output the loaded runs must reproduce."""
    res: dict = {}
    for size in ("512x512", "1024x1024"):
        kind = "image_1024" if size.startswith("1024") else "image_512"
        wall: dict[int, list[float]] = {1: [], STEPS: []}
        digest = None
        for n in (1, STEPS):
            for i in range(REPS + 1):  # the first is a warm-up
                r = interfere(client, kind, ids, b"", steps=n)
                if i:
                    wall[n].append(r["latency_s"])
                if n == STEPS:
                    digest = r["digest"]
        w1, wn = statistics.median(wall[1]), statistics.median(wall[STEPS])
        step = (wn - w1) / (STEPS - 1)
        res[size] = {
            "wall_s": round(wn, 3),
            "wall1_s": round(w1, 3),
            "per_step_s": round(step, 3),
            "fixed_s": round(w1 - step, 3),
            "digest": digest,
        }
    return res


def served_ids(client, links: dict[str, Path]) -> dict:
    """The served id of each linked checkpoint directory (by directory name), keyed like MODEL_IDS."""
    served = [m["id"] for m in client.get("/v1/models").json()["data"]]

    def pick(name: str) -> str:
        return next((i for i in served if i == name or i.endswith("/" + name)), name)

    return {name: pick(name) for name in links}


def worker(
    out: Path, models_dir: str | None = None, log_dir: Path | None = None
) -> dict:
    """The job: start the multi-model server, warm every engine once, measure the baseline and every scenario, write ``out``."""
    import tempfile

    from . import session
    from .target import Server

    entry = session.catalog_entry("qwen3.8-27b-oq4e-mtp")
    dirs = session.model_dirs(models_dir)
    root = Path(tempfile.mkdtemp(prefix="verify-hol-", dir=log_dir or None))
    extra = list(MODEL_IDS.values())
    root, links = session.build_models_dir(entry, extra, dirs, root)
    primary = session.resolve_model_dir(entry, dirs)
    srv = Server(
        primary,
        session.SESSION_ENV,
        (log_dir or Path(tempfile.gettempdir())) / "hol-probe.log",
        models_dir=root,
    )
    try:
        srv.wait_ready()
        c = srv.client()
        by_name = served_ids(c, links)
        ids = {
            kind: by_name[
                session.resolve_model_dir(session.catalog_entry(mid), dirs).name
            ]
            for kind, mid in MODEL_IDS.items()
        }
        chat = by_name[primary.name]
        ids["chat"] = chat
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(primary / "tokenizer.json"))
        ctx: dict[str, Any] = {
            "ids": ids,
            "wav": wav_30s(),
            "tokenizer": tok,
            "idle_digest": {},
            "server_log": str(srv.log),
        }
        for name in dict.fromkeys(
            v for k, v in ids.items() if k != "chat"
        ):  # a multi-model server serves only what was loaded: load each interferer's model first
            r = c.post("/v1/models/load", json={"model": name}, timeout=900)
            if r.status_code != 200:
                raise RuntimeError(
                    f"POST /v1/models/load {name} -> {r.status_code}: {r.text[:200]}"
                )
        for kind in INTERFERERS:  # warm: the first request of each engine loads it, and a load is not what is being measured
            interfere(
                c,
                kind,
                ids,
                ctx["wav"],
                prefill_text(tok, f"warm-{time.time_ns()}")
                if kind == "prefill_32k"
                else None,
            )
        for kind in INTERFERERS:  # the idle outputs the loaded runs must reproduce
            if kind != "prefill_32k":
                ctx["idle_digest"][kind] = interfere(c, kind, ids, ctx["wav"])["digest"]
        res: dict = {
            "chat_model": chat,
            "steps": STEPS,
            "target_gap_s": Hol.TARGET_GAP_S,
            "image_step": image_step_times(c, ids),
            "scenarios": {},
            "failures": [],
        }
        out.parent.mkdir(parents=True, exist_ok=True)
        beat("warm and idle phases done; scenarios start")
        base = run_scenario(c, chat, "baseline", (), ctx)
        ctx["stream_text_sha"] = base["text_sha"]
        res["baseline"] = [base]
        res["failures"] += base["failures"]
        for name, kinds in [(k, (k,)) for k in INTERFERERS] + [("mixed", MIXED)]:
            runs = [run_scenario(c, chat, name, kinds, ctx) for _ in range(REPS)]
            res["scenarios"][name] = {"summary": summarize(runs), "runs": runs}
            res["failures"] += [f for r in runs for f in r["failures"]]
            out.write_text(
                json.dumps(res | {"verdict": "PARTIAL"}, indent=1)
            )  # a job killed later still leaves what it measured
            if any(f.startswith("HUNG") for r in runs for f in r["failures"]):
                break  # a hung stream leaves the server in an unknown state: the finding is the result
        res["failures"] = verdict(res)
        res["verdict"] = "FAIL" if res["failures"] else "PASS"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1))
        return res
    finally:
        srv.stop()


def describe(res: dict) -> str:
    b = res["baseline"][0]
    lines = [
        f"27B stream alone: median chunk gap {b.get('median_outside_s', 0) * 1000:.1f} ms (chunks are speculative-decode rounds, not single tokens), worst {((b.get('max_outside_s') or 0) * 1000):.1f} ms"
    ]
    for k, v in res["scenarios"].items():
        if not isinstance(
            v, dict
        ):  # the lane stamps (device, execution_device, remote_host) ride in the same dicts
            continue
        s = v["summary"]
        lat = {
            r["kind"]: r.get("latency_s")
            for run in v["runs"][:1]
            for r in run.get("requests", [])
        }
        lines.append(
            f"{k:11s} interferers {s['interferer_wall_s']}s {lat} -> stream gap max {s['worst_gap_s']} p99 {s['p99_gap_s']} s (median-of-max {s['median_gap_s']}, stalled share {s['stalled_share']})"
        )
    for size, v in res["image_step"].items():
        if not isinstance(v, dict):
            continue
        lines.append(
            f"z-image {size}: {v['per_step_s']} s/step, fixed encode+VAE+PNG {v.get('fixed_s')} s ({v['wall_s']} s per {res['steps']} steps)"
        )
    lines += [f"FAILED {f}" for f in res.get("failures", [])]
    lines.append(
        f"HOL-PROBE {res.get('verdict', 'FAIL')} (target max gap {res.get('target_gap_s', Hol.TARGET_GAP_S)} s)"
    )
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
