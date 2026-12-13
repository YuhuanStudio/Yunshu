"""SPEC-28 step 1: what does an aux call cost the main LLM, and what latency does the aux call get?

A driver for production's HTTP API (no MLX in this process, so it is a CPU / network client). For each cell it:
  1. waits until production has no request in flight for ``--idle-s`` seconds (a foreign request overlapping a cell
     marks it contended);
  2. starts one long streaming decode on the main LLM (the victim, c1) and records every chunk's arrival time;
  3. makes ``--reps`` aux calls spaced ``--gap-s`` apart, recording each call's start and end;
  4. reports aux latency (p50 / p95), the LLM's decode tok/s inside the call windows against the alone windows of
     the same stream, the longest gap between decode chunks inside the call windows (the stall), and memory.

Tokens come from production's /tokenize applied to the streamed text (an MTP chunk carries several tokens, so
chunk counts would be wrong). Everything fails closed: a cell with an error, no LLM tokens or a not-idle production
is a recorded failure, and the process exits nonzero if any cell failed (at once if the very first cell fails).

Arms: ``gpu`` (production's own engines over HTTP) is here; ``ane`` and ``cpu`` arms are in-process backends added
in ``s28_arms.py`` (Apple Vision, torch CPU) and report through the same cell runner.
"""

from __future__ import annotations

import argparse
import bisect
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from yunshu_verify import paths as host  # noqa: E402

LLM_MODEL = "Qwen4-35B-A3B-oQ4e-mtp"
KEY_FILE = str(host.BUILD_ROOT / "rsi/.api_key")
BASE = "http://127.0.0.1:8000"
VICTIM_PROMPT = (
    "Write the integers from 1 upward, one per line, with no other text. Do not stop."
)


# ---------------------------------------------------------------------------
# analysis (pure; unit-tested on CPU)
# ---------------------------------------------------------------------------


def pctl(values: list[float], q: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def merge_intervals(iv: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def complement(
    span: tuple[float, float], busy: list[tuple[float, float]], margin: float
) -> list[tuple[float, float]]:
    """The alone windows: ``span`` minus every busy interval widened by ``margin`` (queue drain / ramp)."""
    free: list[tuple[float, float]] = []
    cur = span[0]
    for a, b in busy:
        a2, b2 = a - margin, b + margin
        if a2 > cur:
            free.append((cur, min(a2, span[1])))
        cur = max(cur, b2)
    if cur < span[1]:
        free.append((cur, span[1]))
    return [(a, b) for a, b in free if b > a]


class DecodeTrace:
    """Chunk arrival times and cumulative characters of one stream; tokens(t) comes from a tokenizer."""

    def __init__(
        self,
        times: list[float],
        cum_chars: list[int],
        text: str,
        count_tokens: Callable[[str], int],
    ):
        self.times, self.cum_chars, self.text = times, cum_chars, text
        self._count = count_tokens
        self._memo: dict[int, int] = {}

    def tokens_at(self, t: float) -> int:
        i = bisect.bisect_right(self.times, t) - 1
        if i < 0:
            return 0
        n = self.cum_chars[i]
        if n not in self._memo:
            self._memo[n] = self._count(self.text[:n])
        return self._memo[n]

    def rate(
        self, windows: list[tuple[float, float]]
    ) -> tuple[float | None, int, float]:
        tok, dur = 0, 0.0
        for a, b in windows:
            tok += self.tokens_at(b) - self.tokens_at(a)
            dur += b - a
        return (tok / dur if dur > 0 else None), tok, dur

    def gaps(self, windows: list[tuple[float, float]]) -> list[float]:
        """Gaps (ms) between consecutive chunks whose interval overlaps a window: a stall shows as one long gap."""
        out: list[float] = []
        for a, b in windows:
            lo = max(0, bisect.bisect_right(self.times, a) - 1)
            hi = min(len(self.times) - 1, bisect.bisect_left(self.times, b))
            out.extend(
                (self.times[k + 1] - self.times[k]) * 1000 for k in range(lo, hi)
            )
        return out


def summarize(
    trace: DecodeTrace,
    calls: list[tuple[float, float]],
    span: tuple[float, float],
    margin: float = 0.4,
) -> dict:
    """The LLM tok/s alone against during the aux calls, and the decode stall inside them."""
    during = merge_intervals(calls)
    alone = complement(span, during, margin)
    r_alone, t_alone, d_alone = trace.rate(alone)
    r_during, t_during, d_during = trace.rate(during)
    gaps_alone = trace.gaps(alone)
    gaps_during = trace.gaps(during)
    return {
        "llm_alone_tps": r_alone,
        "llm_during_tps": r_during,
        "llm_kept": (r_during / r_alone) if r_alone and r_during is not None else None,
        "alone_tokens": t_alone,
        "alone_s": round(d_alone, 2),
        "during_tokens": t_during,
        "during_s": round(d_during, 2),
        "max_gap_during_ms": round(max(gaps_during), 1) if gaps_during else None,
        "p95_gap_alone_ms": round(pctl(gaps_alone, 0.95) or 0.0, 1),
        "max_gap_alone_ms": round(max(gaps_alone), 1) if gaps_alone else None,
    }


def edit_distance(a: list, b: list) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def _norm(s: str) -> str:
    return "".join(c.lower() if c.isalnum() or c.isspace() else " " for c in s)


def cer(ref: str, hyp: str) -> float:
    r, h = list(" ".join(_norm(ref).split())), list(" ".join(_norm(hyp).split()))
    return edit_distance(r, h) / max(1, len(r))


def wer(ref: str, hyp: str) -> float:
    r, h = _norm(ref).split(), _norm(hyp).split()
    return edit_distance(r, h) / max(1, len(r))


# ---------------------------------------------------------------------------
# production client
# ---------------------------------------------------------------------------


class Prod:
    def __init__(self, base: str = BASE, key_file: str | None = KEY_FILE):
        import httpx

        self.base = base
        self._key = (
            Path(key_file).read_text().strip() if key_file else ""
        )  # never printed
        self.http = httpx.Client(
            base_url=base,
            headers={"Authorization": f"Bearer {self._key}"} if self._key else {},
            timeout=httpx.Timeout(600.0, connect=10.0),
        )

    def get(self, path: str) -> dict:
        r = self.http.get(path, timeout=15)
        r.raise_for_status()
        return r.json()

    def status(self) -> dict:
        return self.get("/v1/yunshu/status")

    def memory(self) -> dict:
        return self.get("/v1/yunshu/memory")

    def active(self) -> int:
        return int(self.status()["requests"]["active"])

    def model_loaded(self, model: str) -> bool:
        return any(
            m.get("id") == model and m.get("loaded") for m in self.status()["models"]
        )

    def mem_snapshot(self) -> dict:
        m = self.memory()
        return {
            "free_gb": m["free_gb"],
            "mlx_active_gb": m["mlx"]["active_gb"],
            "footprint_gb": m["process"]["footprint_gb"],
            "swap_used_gb": m["host"]["swap_used_gb"],
            "pressure": m["host"]["pressure_level"],
            "vm_free_pages": _vm_free_gb(),
        }


def gpuq_foreign_running(own_label_prefix: str = "s28-") -> list[str]:
    """Other gpuq jobs running right now (a foreign GPU or CPU load production's own status cannot see)."""
    try:
        out = subprocess.run(
            [host.GPUQ_BIN, "status"],
            capture_output=True,
            text=True,
            timeout=30,
            env={**os.environ, "GPUQ_DIR": host.GPUQ_DIR_DEFAULT},
        ).stdout
    except Exception as e:
        return [f"status unavailable: {e!r}"]
    return [
        " ".join(ln.split()[:6])
        for ln in out.splitlines()
        if ln.lstrip().startswith(("running", "paused")) and own_label_prefix not in ln
    ]


def _vm_free_gb() -> float | None:
    try:
        out = subprocess.run(
            ["vm_stat"], capture_output=True, text=True, timeout=10
        ).stdout
        page = int(out.split("page size of ")[1].split()[0])
        d = {}
        for line in out.splitlines()[1:]:
            k, _, v = line.partition(":")
            v = v.strip().rstrip(".")
            if v.isdigit():
                d[k.strip()] = int(v)
        return round(
            (d["Pages free"] + d.get("Pages speculative", 0)) * page / 2**30, 2
        )
    except Exception:
        return None


class Victim:
    """One long streaming decode on the main LLM; records (arrival time, cumulative characters)."""

    def __init__(self, prod: Prod, max_tokens: int = 6000):
        self.prod, self.max_tokens = prod, max_tokens
        self.times: list[float] = []
        self.cum: list[int] = []
        self.parts: list[str] = []
        self.error: str | None = None
        self.restarts = 0
        self.finished = threading.Event()
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._t.start()

    def _run(self) -> None:
        import httpx

        body = {
            "model": LLM_MODEL,
            "messages": [{"role": "user", "content": VICTIM_PROMPT}],
            "stream": True,
            "temperature": 0,
            "max_tokens": self.max_tokens,
            "ignore_eos": True,
        }
        n = 0
        try:
            while (
                not self._stop.is_set()
            ):  # a stream that ends (EOS or max_tokens) is restarted: a continuous load
                with (
                    httpx.Client(
                        base_url=self.prod.base,
                        headers=self.prod.http.headers,
                        timeout=httpx.Timeout(600.0, connect=10.0),
                    ) as c,
                    c.stream("POST", "/v1/chat/completions", json=body) as r,
                ):
                    if r.status_code != 200:
                        self.error = f"http {r.status_code}: {r.read()[:200]!r}"
                        return
                    for line in r.iter_lines():
                        if self._stop.is_set():
                            break
                        if not line.startswith("data: ") or line.endswith("[DONE]"):
                            continue
                        try:
                            ch = json.loads(line[6:])["choices"][0]["delta"]
                        except Exception:
                            continue
                        piece = (ch.get("content") or "") + (
                            ch.get("reasoning_content") or ""
                        )
                        if piece:
                            n += len(piece)
                            self.times.append(time.monotonic())
                            self.cum.append(n)
                            self.parts.append(piece)
                    self.restarts += 1
        except Exception as e:  # recorded, the cell fails closed
            if not self._stop.is_set():
                self.error = repr(e)
        finally:
            self.finished.set()

    def stop(self) -> None:
        self._stop.set()
        self._t.join(timeout=15)

    def trace(self, count: Callable[[str], int]) -> DecodeTrace:
        return DecodeTrace(self.times, self.cum, "".join(self.parts), count)


# ---------------------------------------------------------------------------
# cells
# ---------------------------------------------------------------------------


@dataclass
class Cell:
    """One measured placement of one modality."""

    name: str  # e.g. "ocr:gpu:GLM-OCR-bf16"
    modality: str
    arm: str  # gpu | ane | cpu
    call: Callable[
        [], dict
    ]  # one realistic aux call; returns quality fields (cer, ...) or {}
    warm: Callable[[], dict] | None = (
        None  # first call that may load the model (not measured)
    )
    reps: int = 8
    needs_free_gb: float = 8.0  # production free memory required before the load
    notes: str = ""


@dataclass
class Runner:
    prod: Prod
    count: Callable[[str], int]
    idle_s: float = 60.0
    idle_max_wait_s: float = 900.0
    gap_s: float = 2.0
    warm_s: float = 6.0
    out: Path = field(default_factory=lambda: Path("s28.jsonl"))
    extra: dict = field(default_factory=dict)

    def wait_idle(self, idle_s: float | None = None) -> bool:
        need = self.idle_s if idle_s is None else idle_s
        quiet_since = None
        t0 = time.monotonic()
        while time.monotonic() - t0 < self.idle_max_wait_s:
            if self.prod.active() == 0:
                quiet_since = quiet_since or time.monotonic()
                if time.monotonic() - quiet_since >= need:
                    return True
            else:
                quiet_since = None
            if int(time.monotonic() - t0) % 60 < 2:
                print(
                    f"waiting for idle production, {int(time.monotonic() - t0)} s",
                    flush=True,
                )
            time.sleep(2)
        return False

    def emit(self, rec: dict) -> None:
        with self.out.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)

    def run(self, cell: Cell) -> dict:
        rec: dict = {
            "cell": cell.name,
            "modality": cell.modality,
            "arm": cell.arm,
            "ts": time.time(),
        }
        try:
            rec.update(self._run(cell))
            rec["ok"] = True
        except Exception as e:
            rec.update(ok=False, error=repr(e))
        self.emit(rec)
        return rec

    def _guard_memory(self, cell: Cell, rec: dict) -> None:
        snap = self.prod.mem_snapshot()
        rec["mem_before"] = snap
        rec["gpuq_foreign_before"] = gpuq_foreign_running()
        if cell.arm == "gpu" and snap["free_gb"] < cell.needs_free_gb + 20:
            raise RuntimeError(
                f"refusing to load: free {snap['free_gb']} GiB < {cell.needs_free_gb}+20"
            )
        if not self.prod.model_loaded(LLM_MODEL):
            raise RuntimeError(f"{LLM_MODEL} is not loaded in production")

    def _run(self, cell: Cell) -> dict:
        rec: dict = {}
        self._guard_memory(cell, rec)
        if not self.wait_idle():
            raise RuntimeError(
                "production not idle (foreign client) within the wait budget"
            )
        if cell.warm is not None:
            t0 = time.monotonic()
            rec["warm"] = cell.warm()
            rec["load_s"] = round(time.monotonic() - t0, 2)
            rec["mem_after_load"] = self.prod.mem_snapshot()
            if not self.prod.model_loaded(LLM_MODEL):
                raise RuntimeError(
                    f"{LLM_MODEL} was evicted by the aux load (MEM-SWAP1 evidence)"
                )
            if not self.wait_idle(10):
                raise RuntimeError("production not idle after the warm call")
        # phase A: aux alone (no LLM decode)
        alone_lat, quality = [], []
        for _ in range(cell.reps):
            t0 = time.monotonic()
            q = cell.call()
            alone_lat.append(time.monotonic() - t0)
            quality.append(q)
            time.sleep(0.5)
        rec["aux_alone_p50_s"] = round(statistics.median(alone_lat), 4)
        rec["aux_alone_p95_s"] = round(pctl(alone_lat, 0.95) or 0, 4)
        # phase B: the same calls while the main LLM decodes
        v = Victim(self.prod)
        v.start()
        t_wait = time.monotonic()
        while (
            not v.times and not v.finished.is_set() and time.monotonic() - t_wait < 120
        ):
            time.sleep(0.05)
        if not v.times:
            v.stop()
            raise RuntimeError(f"main LLM produced no token: {v.error}")
        time.sleep(self.warm_s)
        span0 = v.times[0]
        calls: list[tuple[float, float]] = []
        lat: list[float] = []
        peak_active = 0
        load_q = []
        try:
            for _ in range(cell.reps):
                time.sleep(self.gap_s)
                a = time.monotonic()
                q = cell.call()
                b = time.monotonic()
                calls.append((a, b))
                lat.append(b - a)
                load_q.append(q)
                peak_active = max(peak_active, self.prod.active())
                if v.finished.is_set():
                    raise RuntimeError(f"the victim stream ended early: {v.error}")
            time.sleep(self.gap_s)
        finally:
            span1 = time.monotonic()
            v.stop()
        if v.error:
            raise RuntimeError(f"victim stream error: {v.error}")
        trace = v.trace(self.count)
        rec.update(summarize(trace, calls, (span0, span1)))
        rec["aux_loaded_p50_s"] = round(statistics.median(lat), 4)
        rec["aux_loaded_p95_s"] = round(pctl(lat, 0.95) or 0, 4)
        rec["aux_lat_s"] = [round(x, 4) for x in lat]
        rec["reps"] = cell.reps
        rec["victim_restarts"] = v.restarts
        rec["peak_active_seen"] = peak_active
        # a foreign request: more in flight than the victim plus one aux call (small-LLM aux counts one row)
        rec["contended"] = peak_active > 2
        rec["quality_alone"] = quality[:2]
        rec["quality_loaded"] = load_q[:2]
        rec["mem_after"] = self.prod.mem_snapshot()
        rec["gpuq_foreign_after"] = gpuq_foreign_running()
        if rec["gpuq_foreign_before"] or rec["gpuq_foreign_after"]:
            rec["contended"] = True
        if not self.wait_idle(5):
            rec["contended"] = True
        return rec


def load_counter(prod: Prod) -> Callable[[str], int]:
    """Exact token counts from the served model's own tokenizer (production /tokenize), asked only after a cell."""

    def count(text: str) -> int:
        if not text:
            return 0
        r = prod.http.post(
            "/tokenize",
            json={"model": LLM_MODEL, "prompt": text, "add_special_tokens": False},
            timeout=60,
        )
        r.raise_for_status()
        return int(r.json()["count"])

    return count


# ---------------------------------------------------------------------------
# GPU arm: production's own engines over HTTP
# ---------------------------------------------------------------------------

PARAGRAPH = (
    "The quarterly review covers three themes. First, the local inference server now answers most requests "
    "without leaving the machine, which cut the median response time and removed the per-token bill. Second, "
    "the retrieval index grew to forty thousand chunks, so reranking the top candidates matters more than "
    "embedding speed. Third, voice input and spoken replies must feel instant, because a pause longer than a "
    "second breaks the conversation. The next milestone is to run all of these beside the main model without "
    "slowing it down."
)


def make_screenshot(path: Path) -> str:
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (1920, 1080), "white")
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 30)
    except Exception:
        font = ImageFont.load_default()
    words, lines, cur = PARAGRAPH.split(), [], ""
    for w in words:
        if len(cur) + len(w) > 90:
            lines.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    lines.append(cur)
    y = 80
    for _ in range(3):
        for ln in lines:
            d.text((100, y), ln, fill="black", font=font)
            y += 52
        y += 40
    img.save(path)
    return " ".join([" ".join(lines)] * 3)


def gpu_cells(prod: Prod, work: Path, only: set[str]) -> list[Cell]:
    import httpx

    h = prod.http
    shot = work / "screenshot.png"
    shot_text = make_screenshot(shot)
    cells: list[Cell] = []

    def post(path: str, **kw):
        r = h.post(path, **kw)
        if r.status_code != 200:
            raise RuntimeError(f"{path} http {r.status_code}: {r.text[:200]}")
        return r

    def ocr_call(model: str):
        def f():
            with shot.open("rb") as fh:
                r = post(
                    "/v1/ocr",
                    files={"file": ("s.png", fh, "image/png")},
                    data={"model": model},
                )
            text = r.json().get("text") or json.dumps(r.json())
            return {"cer": round(cer(shot_text, text), 4), "chars": len(text)}

        return f

    emb_texts = [(PARAGRAPH + f" Chunk {i}.") for i in range(32)]

    def embed_call(model: str):
        def f():
            r = post("/v1/embeddings", json={"model": model, "input": emb_texts})
            d = r.json()["data"]
            if len(d) != 32:
                raise RuntimeError("embedding count")
            return {"dim": len(d[0]["embedding"])}

        return f

    docs = [f"{PARAGRAPH[: 60 + 7 * i]} item {i}" for i in range(20)]

    def rerank_call(model: str):
        def f():
            r = post(
                "/v1/rerank",
                json={
                    "model": model,
                    "query": "voice replies must be instant",
                    "documents": docs,
                },
            )
            res = r.json().get("results") or []
            return {"top": [x.get("index") for x in res[:3]]}

        return f

    speech_text = (
        "Please remind me that the quarterly review starts at nine tomorrow, and send the summary "
        "to the whole team before lunch."
    )

    def tts_call(model: str, voice: str = "af_heart"):
        def f():
            r = post(
                "/v1/audio/speech",
                json={
                    "model": model,
                    "input": speech_text[:90],
                    "voice": voice,
                    "response_format": "wav",
                },
            )
            return {"bytes": len(r.content)}

        return f

    def speech_wav() -> Path:
        p = work / "speech.wav"
        if not p.exists():
            r = post(
                "/v1/audio/speech",
                json={
                    "model": "Kokoro-82M-bf16",
                    "input": speech_text,
                    "voice": "af_heart",
                    "response_format": "wav",
                },
            )
            p.write_bytes(r.content)
        return p

    def asr_call(model: str):
        def f():
            with speech_wav().open("rb") as fh:
                r = post(
                    "/v1/audio/transcriptions",
                    files={"file": ("s.wav", fh, "audio/wav")},
                    data={"model": model},
                )
            return {"wer": round(wer(speech_text, r.json().get("text", "")), 4)}

        return f

    def image_call():
        r = post(
            "/v1/images/generations",
            json={
                "model": "Z-Image-Turbo-MLX-4bit",
                "prompt": "a red bicycle leaning on a brick wall, morning light",
                "size": "1024x1024",
                "num_inference_steps": 8,
                "response_format": "b64_json",
            },
        )
        return {"n": len(r.json().get("data", []))}

    story = (PARAGRAPH + " ") * 2

    def llm_call(model: str):
        def f():
            r = post(
                "/v1/chat/completions",
                json={
                    "model": model,
                    "messages": [
                        {
                            "role": "user",
                            "content": "Summarize this in about 150 words:\n" + story,
                        }
                    ],
                    "max_tokens": 200,
                    "temperature": 0,
                },
            )
            u = r.json().get("usage", {})
            return {"completion_tokens": u.get("completion_tokens")}

        return f

    def mk(name, modality, call, reps=8, free=4.0, warm=True):
        cells.append(
            Cell(name, modality, "gpu", call, call if warm else None, reps, free)
        )

    mk(
        "embedding:gpu:Qwen3-Embedding-0.6B",
        "embedding",
        embed_call("Qwen3-Embedding-0.6B"),
        10,
        2,
    )
    mk(
        "rerank:gpu:Qwen3-Reranker-0.6B",
        "rerank",
        rerank_call("Qwen3-Reranker-0.6B"),
        10,
        2,
    )
    mk("ocr:gpu:GLM-OCR-bf16", "ocr", ocr_call("GLM-OCR-bf16"), 6, 4)
    mk("tts:gpu:Kokoro-82M-bf16", "tts", tts_call("Kokoro-82M-bf16"), 8, 2)
    mk("asr:gpu:whisper-small-mlx", "asr", asr_call("whisper-small-mlx"), 8, 2)
    mk("asr:gpu:Qwen3-ASR-1.7B-bf16", "asr", asr_call("Qwen3-ASR-1.7B-bf16"), 8, 6)
    mk(
        "tts:gpu:Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16",
        "tts",
        tts_call("Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16", "alloy"),
        6,
        6,
    )
    mk("llm:gpu:Qwen3.5-2B-MLX-bf16", "llm", llm_call("Qwen3.5-2B-MLX-bf16"), 8, 8)
    mk("image:gpu:Z-Image-Turbo-MLX-4bit", "image", image_call, 4, 10)

    def voice_turn():
        a = asr_call("Qwen3-ASR-1.7B-bf16")()
        t = tts_call("Kokoro-82M-bf16")()
        return {**a, **t}

    def doc_turn():
        o = ocr_call("GLM-OCR-bf16")()
        e = embed_call("Qwen3-Embedding-0.6B")()
        return {**o, **e}

    def doc_turn_par():
        res: dict = {}
        errs: list = []

        def run(f):
            try:
                res.update(f())
            except Exception as ex:
                errs.append(ex)

        ts = [
            threading.Thread(target=run, args=(f,))
            for f in (ocr_call("GLM-OCR-bf16"), embed_call("Qwen3-Embedding-0.6B"))
        ]
        [t.start() for t in ts]
        [t.join() for t in ts]
        if errs:
            raise errs[0]
        return res

    mk("turn:voice(asr+tts):gpu", "turn", voice_turn, 6, 1)
    mk("turn:doc(ocr+embed):gpu", "turn", doc_turn, 6, 1)
    mk("turn:doc_parallel(ocr||embed):gpu", "turn", doc_turn_par, 6, 1)
    _ = httpx
    return [
        c for c in cells if not only or c.name.split(":")[0] in only or c.name in only
    ]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--arms", default="gpu")
    ap.add_argument(
        "--cells", default="", help="comma list of modalities or full cell names"
    )
    ap.add_argument("--idle-s", type=float, default=60.0)
    ap.add_argument("--idle-max-wait-s", type=float, default=900.0)
    ap.add_argument("--list", action="store_true")
    ap.add_argument(
        "--dry",
        action="store_true",
        help="build cells and fixtures, no production writes",
    )
    a = ap.parse_args(argv)
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    prod = Prod()
    only = {x for x in a.cells.split(",") if x}
    cells: list[Cell] = []
    for arm in a.arms.split(","):
        if arm == "gpu":
            cells += gpu_cells(prod, work, only)
        else:
            from s28_arms import arm_cells  # in-process ANE / CPU backends

            cells += arm_cells(arm, work, only)
    if a.list or a.dry:
        for c in cells:
            print(c.name, c.reps)
        return 0
    if not cells:
        print("no cell matched --cells; refusing an empty run", file=sys.stderr)
        return 3
    runner = Runner(
        prod, load_counter(prod), a.idle_s, a.idle_max_wait_s, out=Path(a.out)
    )
    failed = 0
    for i, c in enumerate(cells):
        rec = runner.run(c)
        if not rec["ok"]:
            failed += 1
            if i == 0:  # the first rep failed: stop at once
                print("first cell failed; exiting", file=sys.stderr)
                return 2
    print(
        json.dumps({"complete": True, "cells": len(cells), "failed": failed}),
        flush=True,
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    raise SystemExit(main())
