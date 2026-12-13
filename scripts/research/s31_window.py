"""SPEC-31 production-stop window: native ANE embedding / rerank beside Qwen4 decode, the three arms and the cost split.

No Core ML anywhere. One private server (Qwen4 victim, the settings given by --set) per job; the native ANE arms run in this
process (numpy + python/yunshu_engine/ane/native; no MLX here). For every cell and for 1 and 2 victim streams: 8 s alone,
>= 12 s of back-to-back aux calls, 4 s alone; Qwen4 tok/s kept, the worst decode gap, aux p50/p95 latency, CPU seconds per call,
and the quality against the GPU path (cosine for embeddings, rank agreement for rerankers).

Cell names (--cells, comma separated):
  none                      the same windows with no aux call: the measurement noise floor
  gpu:embed | gpu:q3rerank | gpu:bgebase | gpu:bgem3     production's GPU engines over HTTP (slice set by --set YUNSHU_AUX_SLICE_MS=...)
  served:bgebase | served:bgem3   the same HTTP call against a server started with --set YUNSHU_AUX_PLACEMENT=rerank=ane (the wired path)
  ane:q3embed | ane:q3rerank | ane:bgebase | ane:bgem3   native ANE, this process
  ane_qos:<m>               the same on a thread at background QoS (is it the P-core dispatch?)
  ane_proc:<m>              the same in a child process under taskpolicy -b (is it this process at all?)
  host:<m>                  tokenise + pack + a null device: the CPU side of a call with no ANE work
  media:tts | media:image | media:ocr                    the S28 media calls (decode gap of a sliced or unsliced aux call)
  recall                    recall@10 of the native embeddings against the GPU path on >= 1000 chunks (not a window cell)
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "python"))

import s28_coexist as sc  # noqa: E402
import s31_native as sn  # noqa: E402

from yunshu_verify import paths as host  # noqa: E402

PY = host.PYTHON
QOS_BACKGROUND = 0x09
GPU_IDS = {
    "embed": "Qwen3-Embedding-0.6B",
    "q3rerank": "Qwen3-Reranker-0.6B",
    "bgebase": "bge-reranker-base",
    "bgem3": "bge-reranker-v2-m3-mlx-affine8",
}
NATIVE = {
    "q3embed": "q3-embed",
    "q3rerank": "q3-rerank",
    "bgebase": "bge-base",
    "bgem3": "bge-m3",
}


# ── pure helpers (unit-tested) ────────────────────────────────────────────────


def combine_victims(summaries: list[dict]) -> dict:
    """Several victim streams in one window: kept = total rate during / total rate alone; the gap is the worst of them."""
    alone = [s["llm_alone_tps"] for s in summaries if s.get("llm_alone_tps")]
    during = [
        s["llm_during_tps"] for s in summaries if s.get("llm_during_tps") is not None
    ]
    if not alone or len(during) != len(summaries):
        return {"llm_kept": None}
    gaps = [
        s["max_gap_during_ms"]
        for s in summaries
        if s.get("max_gap_during_ms") is not None
    ]
    return {
        "llm_alone_tps": round(sum(alone), 1),
        "llm_during_tps": round(sum(during), 1),
        "llm_kept": round(sum(during) / sum(alone), 3),
        "max_gap_during_ms": max(gaps) if gaps else None,
        "p95_gap_alone_ms": max(s["p95_gap_alone_ms"] for s in summaries),
    }


def parse_powermetrics(text: str) -> dict:
    out: dict = {}
    for key, rx in (
        ("ane_mw", r"ANE Power:\s*([\d.]+)\s*mW"),
        ("gpu_mw", r"GPU Power:\s*([\d.]+)\s*mW"),
        ("cpu_mw", r"CPU Power:\s*([\d.]+)\s*mW"),
        ("gpu_active_pct", r"GPU HW active residency:\s*([\d.]+)%"),
    ):
        v = [float(x) for x in re.findall(rx, text)]
        if v:
            out[key] = round(sum(v) / len(v), 2)
    return out


def _logit(v: np.ndarray) -> np.ndarray:
    """Probabilities (all inside [0, 1]) to logits; anything else is already a logit."""
    v = np.asarray(v, float)
    if v.min() >= 0.0 and v.max() <= 1.0:
        v = np.clip(v, 1e-9, 1 - 1e-9)
        return np.log(v / (1 - v))
    return v


def rank_agreement(a: np.ndarray, b: np.ndarray) -> dict:
    """How two scorers agree on one candidate list: order, top-1 / top-3, and the logit-space correlation (the ranks of the many
    clearly irrelevant candidates are noise for any scorer, so the Spearman over all of them says little)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ra, rb = np.argsort(np.argsort(-a)), np.argsort(np.argsort(-b))
    la, lb = _logit(a), _logit(b)
    return {
        "top1_same": bool(a.argmax() == b.argmax()),
        "top3_set_same": bool(set(np.argsort(-a)[:3]) == set(np.argsort(-b)[:3])),
        "order_same": bool((ra == rb).all()),
        "spearman": round(float(np.corrcoef(ra, rb)[0, 1]), 4),
        "logit_pearson": round(float(np.corrcoef(la, lb)[0, 1]), 4),
        "logit_abs_diff_mean": round(float(np.abs(la - lb).mean()), 4),
        "scores_a": [round(float(x), 4) for x in la],
        "scores_b": [round(float(x), 4) for x in lb],
    }


# ── arms ──────────────────────────────────────────────────────────────────────


class Arm:
    def __init__(self, name: str, kind: str):
        self.name, self.kind = name, kind
        self._cpu = 0.0
        self._n = 0

    def setup(self) -> dict:
        return {}

    def call(self) -> None:
        raise NotImplementedError

    def close(self) -> None:
        pass

    def timed(self) -> None:
        c0 = time.process_time()
        self.call()
        self._cpu += time.process_time() - c0
        self._n += 1

    def cpu_per_call(self) -> float | None:
        return self._cpu / self._n if self._n else None


class NoneArm(Arm):
    def call(self):
        time.sleep(0.5)


class GpuArm(Arm):
    """Production's own engine over HTTP; ``served`` names the same call when the server's placement sends it to the native ANE."""

    def __init__(self, prod, key: str, label: str = "gpu"):
        super().__init__(f"{label}:{key}", "embed" if key == "embed" else "rerank")
        self.prod, self.key = prod, key
        self.docs = sn.docs20()

    def scores(self) -> np.ndarray:
        if self.key == "embed":
            r = self.prod.http.post(
                "/v1/embeddings",
                json={"model": GPU_IDS["embed"], "input": sn.texts32()},
            )
            if r.status_code != 200:
                raise RuntimeError(f"gpu embed http {r.status_code}: {r.text[:200]}")
            v = np.array([d["embedding"] for d in r.json()["data"]], np.float32)
            return v / np.linalg.norm(v, axis=1, keepdims=True)
        r = self.prod.http.post(
            "/v1/rerank",
            json={
                "model": GPU_IDS[self.key],
                "query": sn.QUERY,
                "documents": self.docs,
            },
        )
        if r.status_code != 200:
            raise RuntimeError(
                f"gpu rerank {self.key} http {r.status_code}: {r.text[:200]}"
            )
        out = np.zeros(len(self.docs))
        for x in r.json()["results"]:
            out[x["index"]] = x["relevance_score"]
        return out

    def setup(self):
        got = self.scores()  # loads the model on demand
        # the raw scores of the fixed candidate list, so another job's scorer can be compared offline (embeddings are too big to keep)
        return (
            {"scores": [round(float(x), 5) for x in got]}
            if self.kind == "rerank"
            else {}
        )

    def call(self):
        self.scores()


class AneArm(Arm):
    """A native-ANE model in this process; ``mode`` is plain | qos | host."""

    def __init__(
        self,
        key: str,
        cache: Path,
        mode: str = "plain",
        per_program: int | None = None,
        w8: bool = False,
    ):
        super().__init__(
            f"ane{'' if mode == 'plain' else '_' + mode}{'_w8' if w8 else ''}:{key}",
            "embed" if key == "q3embed" else "rerank",
        )
        self.key, self.cache, self.mode = key, cache, mode
        self.model_name = NATIVE[key]
        self.per_program = per_program
        self.w8 = w8
        self.ex: ThreadPoolExecutor | None = None

    def setup(self):
        k = self.per_program or sn.MODELS[self.model_name][2][0]
        self.m = sn.make(self.model_name, self.cache, k)
        self.m.w8 = self.w8  # int8 weights: half the bytes a pass streams (Qwen3 only)
        self.work = sn.workload(self.model_name, self.m)
        if self.mode == "host":
            self.work = self._host_only()
        self.work()  # compile + warm
        if self.mode == "qos":
            self.ex = ThreadPoolExecutor(
                1,
                initializer=lambda: ctypes.CDLL(None).pthread_set_qos_class_self_np(
                    QOS_BACKGROUND, 0
                ),
            )
        return {"per_program": k, "weight_bytes": sn.weight_bytes(self.m)}

    def _host_only(self):
        """The same workload with the device replaced by a null stack: tokenise, pack, mask, final norm, heads."""

        class _Null:
            def __init__(self, m, t):
                self.m, self.t = m, t

            def run(self, side, x):
                return np.zeros((x.shape[0], self.t), np.float32) + 1.0

        for t in self.m.buckets:
            self.m.stacks[t] = _Null(self.m, t)
        return sn.workload(self.model_name, self.m)

    def call(self):
        if self.ex is not None:
            self.ex.submit(self.work).result()
        else:
            self.work()

    def close(self):
        if self.ex is not None:
            self.ex.shutdown()
        if hasattr(self, "m") and self.mode != "host":
            self.m.close()

    def quality(self, gpu: GpuArm) -> dict:
        got = self.work() if self.mode == "plain" else None
        if got is None:
            return {}
        ref = gpu.scores()
        if self.kind == "embed":
            g = np.asarray(got, np.float32)
            c = (g * ref).sum(1)
            return {
                "cos_min": round(float(c.min()), 5),
                "cos_mean": round(float(c.mean()), 5),
            }
        return rank_agreement(np.asarray(got), ref)


class ProcArm(Arm):
    """The native model in a child process under ``taskpolicy -b`` (background CPU / IO policy)."""

    def __init__(self, key: str, cache: Path):
        super().__init__(f"ane_proc:{key}", "embed" if key == "q3embed" else "rerank")
        self.key, self.cache = key, cache

    def setup(self):
        self.p = subprocess.Popen(
            [
                "/usr/sbin/taskpolicy",
                "-b",
                PY,
                str(Path(__file__).resolve()),
                "--worker",
                NATIVE[self.key],
                str(self.cache),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            env={**os.environ, "PYTHONPATH": str(HERE.parents[1] / "python")},
        )
        self._ask()
        return {"worker_pid": self.p.pid}

    def _ask(self) -> dict:
        assert self.p.stdin and self.p.stdout
        self.p.stdin.write("go\n")
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError("worker exited")
        d = json.loads(line)
        if "error" in d:
            raise RuntimeError(d["error"])
        return d

    def call(self):
        d = self._ask()
        self._cpu += d["cpu"]
        self._n += 1

    def timed(self):
        self.call()  # the child's CPU seconds are reported by the child

    def close(self):
        with contextlib.suppress(Exception):
            if self.p.poll() is None:
                self.p.kill()


def worker_main(model_name: str, cache: str) -> int:
    m = sn.make(model_name, Path(cache), sn.MODELS[model_name][2][0])
    fn = sn.workload(model_name, m)
    for _ in sys.stdin:
        try:
            c0, t0 = time.process_time(), time.perf_counter()
            fn()
            print(
                json.dumps(
                    {
                        "ms": round((time.perf_counter() - t0) * 1000, 1),
                        "cpu": time.process_time() - c0,
                    }
                ),
                flush=True,
            )
        except Exception as e:
            print(json.dumps({"error": repr(e)}), flush=True)
    return 0


class MediaArm(Arm):
    def __init__(self, cell):
        super().__init__(cell.name, cell.modality)
        self.cell = cell

    def setup(self):
        """Warm call, then three timed calls with no victim (the latency alone) and the call's fidelity fields
        (cer / wer / bytes) from the last one."""
        if self.cell.warm:
            self.cell.warm()
        lat, q = [], {}
        for _ in range(3):
            t0 = time.monotonic()
            q = self.cell.call() or {}
            lat.append(time.monotonic() - t0)
        return {"alone_p50_s": round(float(np.median(lat)), 4), "fidelity": q}

    def call(self):
        self.last = self.cell.call()


# ── powermetrics ──────────────────────────────────────────────────────────────


class PowerSampler:
    """``sudo -n powermetrics`` around a cell when readable without a password; else a recorded 'unavailable'."""

    def __init__(self):
        self.ok, self.why, self.p = False, "", None
        try:
            r = subprocess.run(
                ["sudo", "-n", "powermetrics", "--samplers", "ane_power,gpu_power,cpu_power", "-n", "1", "-i", "500"],
                capture_output=True, text=True, timeout=20,
            )  # fmt: skip
            self.ok = r.returncode == 0 and "ANE" in r.stdout
            self.why = (
                ""
                if self.ok
                else (r.stderr.strip().splitlines() or ["no ANE field"])[0][:120]
            )
        except Exception as e:
            self.why = repr(e)[:120]

    def start(self, path: Path) -> None:
        if self.ok:
            self.f = path.open("w")
            self.p = subprocess.Popen(
                [
                    "sudo",
                    "-n",
                    "powermetrics",
                    "--samplers",
                    "ane_power,gpu_power,cpu_power",
                    "-i",
                    "1000",
                ],
                stdout=self.f,
            )

    def stop(self) -> dict:
        if not self.p:
            return {"powermetrics": "unavailable: " + self.why}
        self.p.terminate()
        with contextlib.suppress(Exception):
            self.p.wait(10)
        self.f.close()
        return {"powermetrics": parse_powermetrics(Path(self.f.name).read_text())}


# ── window cell ───────────────────────────────────────────────────────────────


def run_cell(
    prod,
    count,
    arm: Arm,
    conc: int,
    power: PowerSampler,
    work: Path,
    alone_s=8.0,
    load_s=12.0,
    tail_s=4.0,
    warm_s=6.0,
) -> dict:
    rec: dict = {
        "cell": f"{arm.name}:c{conc}",
        "arm": arm.name,
        "kind": arm.kind,
        "conc": conc,
        "ts": time.time(),
    }
    vs = [sc.Victim(prod) for _ in range(conc)]
    for v in vs:
        v.start()
    try:
        t0 = time.monotonic()
        while time.monotonic() - t0 < 120 and not all(v.times for v in vs):
            if any(v.error for v in vs):
                raise RuntimeError(f"victim error: {[v.error for v in vs]}")
            time.sleep(0.05)
        if not all(v.times for v in vs):
            raise RuntimeError("a victim produced no token")
        time.sleep(warm_s)
        span0 = time.monotonic()
        power.start(work / f"power-{arm.name.replace(':', '_')}-c{conc}.txt")
        time.sleep(alone_s)
        calls: list[tuple[float, float]] = []
        end = time.monotonic() + load_s
        arm._cpu, arm._n = 0.0, 0
        while time.monotonic() < end:
            a = time.monotonic()
            arm.timed()
            calls.append((a, time.monotonic()))
            time.sleep(0.05)
            if any(v.finished.is_set() for v in vs):
                raise RuntimeError("a victim stream ended early")
        time.sleep(tail_s)
        span1 = time.monotonic()
        rec.update(power.stop())
    finally:
        for v in vs:
            v.stop()
    rec.update(
        combine_victims(
            [sc.summarize(v.trace(count), calls, (span0, span1)) for v in vs]
        )
    )
    lat = [b - a for a, b in calls]
    rec.update(
        calls=len(calls),
        load_window_s=round(sum(lat), 2),
        aux_p50_s=round(float(np.median(lat)), 4),
        aux_p95_s=round(float(np.percentile(lat, 95)), 4),
        cpu_s_per_call=None
        if arm.cpu_per_call() is None
        else round(arm.cpu_per_call(), 4),
    )
    if rec.get("llm_kept") is None:
        raise RuntimeError(f"no LLM rate in the windows: {rec}")
    return rec


# ── recall@10 ─────────────────────────────────────────────────────────────────


def gpu_embed(prod, texts: list[str], batch: int) -> np.ndarray:
    out = []
    for i in range(0, len(texts), batch):
        r = prod.http.post(
            "/v1/embeddings",
            json={"model": GPU_IDS["embed"], "input": texts[i : i + batch]},
        )
        if r.status_code != 200:
            raise RuntimeError(f"embeddings http {r.status_code}: {r.text[:200]}")
        out += [d["embedding"] for d in r.json()["data"]]
    v = np.asarray(out, np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def recall_step(prod, cache: Path) -> dict:
    corp = build_corpus(HERE.parents[1])
    nq = len(corp["queries"])
    texts = corp["queries"] + corp["chunks"]
    gpu32, gpu5 = gpu_embed(prod, texts, 32), gpu_embed(prod, texts, 5)
    k = sn.MODELS["q3-embed"][2][0]
    m = sn.make("q3-embed", cache, k)
    t0 = time.time()
    ane = m.embed_texts(texts)
    rec = {
        "step": "recall",
        "chunks": len(corp["chunks"]),
        "queries": nq,
        "ane_embed_s": round(time.time() - t0, 1),
    }
    for name, e in (("gpu_batch5_vs_batch32", gpu5), ("ane_vs_gpu", ane)):
        c = (e * gpu32).sum(1)
        rec[name] = {
            **recall_at_k(gpu32[:nq], gpu32[nq:], e[:nq], e[nq:]),
            "cos_min": round(float(c.min()), 5),
            "cos_mean": round(float(c.mean()), 5),
        }
    m.close()
    return rec


def build_corpus(
    root: Path, n_chunks: int = 1200, words: int = 75, n_queries: int = 100
) -> dict:
    """Deterministic chunks of the tracked docs (no docs/research) and queries cut from the middle of every k-th chunk."""
    files = subprocess.run(
        ["git", "ls-files", "docs/*.md", "docs/**/*.md", "README.md"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    ws: list[str] = []
    for f in sorted(files):
        if f.startswith("docs/research"):
            continue
        ws += [
            w
            for w in (root / f).read_text(errors="ignore").split()
            if any(c.isalpha() for c in w)
        ]
        if len(ws) >= n_chunks * words:
            break
    chunks = [
        " ".join(ws[i * words : (i + 1) * words])
        for i in range(min(n_chunks, len(ws) // words))
    ]
    if len(chunks) < 1000:
        raise RuntimeError(f"corpus has only {len(chunks)} chunks")
    step = len(chunks) // n_queries
    return {
        "chunks": chunks,
        "queries": [
            " ".join(chunks[i * step].split()[20:36]) for i in range(n_queries)
        ],
    }


def recall_at_k(
    ref_q: np.ndarray, ref_c: np.ndarray, q: np.ndarray, c: np.ndarray, k: int = 10
) -> dict:
    """Mean overlap of the top-k chunk sets (and the top-1 agreement) between two embedding paths over the same queries."""

    def top(qe, ce):
        qe = qe / np.linalg.norm(qe, axis=1, keepdims=True)
        ce = ce / np.linalg.norm(ce, axis=1, keepdims=True)
        return np.argsort(-(qe @ ce.T), axis=1)[:, :k]

    a, b = top(ref_q, ref_c), top(q, c)
    return {
        f"recall@{k}": round(
            float(
                np.mean([len(set(x) & set(y)) / k for x, y in zip(a, b, strict=True)])
            ),
            4,
        ),
        "top1_same": round(float(np.mean(a[:, 0] == b[:, 0])), 4),
    }


# ── main ──────────────────────────────────────────────────────────────────────


def build_arms(spec: str, prod, cache: Path, work: Path) -> list[Arm]:
    kind, _, key = spec.partition(":")
    if kind == "none":
        return [NoneArm("none", "none")]
    if kind == "gpu":
        return [GpuArm(prod, key)]
    if kind == "served":
        return [GpuArm(prod, key, "served")]
    if kind == "ane":
        return [AneArm(key, cache)]
    if kind == "ane_w8":
        return [AneArm(key, cache, w8=True)]
    if kind == "ane_qos":
        return [AneArm(key, cache, "qos")]
    if kind == "host":
        return [AneArm(key, cache, "host")]
    if kind == "ane_proc":
        return [ProcArm(key, cache)]
    if kind == "media":
        names = {
            "tts": "tts:gpu:Kokoro-82M-bf16",
            "tts2": "tts:gpu:Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16",
            "image": "image:gpu:Z-Image-Turbo-MLX-4bit",
            "ocr": "ocr:gpu:GLM-OCR-bf16",
            "asr_whisper": "asr:gpu:whisper-small-mlx",
            "asr_qwen3": "asr:gpu:Qwen3-ASR-1.7B-bf16",
            "voice": "turn:voice(asr+tts):gpu",
            "doc": "turn:doc(ocr+embed):gpu",
        }
        cells = sc.gpu_cells(prod, work, {names[key]})
        return [MediaArm(c) for c in cells]
    raise SystemExit(f"unknown cell {spec!r}")


def main(argv: list[str] | None = None) -> int:
    if argv is None and len(sys.argv) > 1 and sys.argv[1] == "--worker":
        return worker_main(sys.argv[2], sys.argv[3])
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", default=str(HERE.parents[1]))
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--cells", required=True)
    ap.add_argument("--concs", default="1,2")
    ap.add_argument(
        "--set", action="append", default=[], help="KEY=VALUE for the private server"
    )
    ap.add_argument("--port", type=int, default=18992)
    ap.add_argument(
        "--after",
        action="append",
        default=[],
        help="a command run against the same server after the cells ({url} {work} {out} are substituted); "
        "a nonzero exit counts as a failure",
    )
    ap.add_argument("--ready-s", type=float, default=600)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(argv)
    specs = [x for x in a.cells.split(",") if x]
    work, out, cache = Path(a.work), Path(a.out), Path(a.cache)
    work.mkdir(parents=True, exist_ok=True)
    if a.dry:
        corp = build_corpus(Path(a.tree))
        print(
            {
                "cells": specs,
                "chunks": len(corp["chunks"]),
                "queries": len(corp["queries"]),
                "sets": a.set,
            }
        )
        return 0
    from s28_ab import serve_cmd, wait_ready

    url = f"http://127.0.0.1:{a.port}"
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("ANTHROPIC_", "OPENAI_", "YUNSHU_"))
    }
    env.update(
        PYTHONPATH=str(Path(a.tree) / "python"),
        HF_HUB_OFFLINE="1",
        NO_PROXY="127.0.0.1",
    )
    with (work / "server.log").open("wb") as lf:
        proc = subprocess.Popen(
            serve_cmd(a.port, a.set),
            stdout=lf,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
            cwd=a.tree,
        )
    try:
        wait_ready(url, proc, a.ready_s)
        prod = sc.Prod(base=url, key_file=None)
        if prod.http.get("/v1/models", timeout=10).status_code != 200:
            print("preflight /v1/models failed", flush=True)
            return 4
        prod.http.post(
            "/v1/chat/completions",
            json={
                "model": sc.LLM_MODEL,
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 4,
            },
            timeout=900,
        ).raise_for_status()

        def beat():
            while True:
                time.sleep(30)
                print(f"heartbeat {time.strftime('%H:%M:%S')}", flush=True)

        threading.Thread(target=beat, daemon=True).start()

        def emit(rec: dict) -> None:
            with out.open("a") as f:
                f.write(json.dumps({**rec, "sets": a.set}) + "\n")
            print(json.dumps(rec), flush=True)

        count = sc.load_counter(prod)
        power = PowerSampler()
        emit({"step": "powermetrics", "readable": power.ok, "why": power.why})
        failed, first = 0, True
        for spec in specs:
            if spec == "recall":
                try:
                    emit(recall_step(prod, cache))
                except Exception as e:
                    emit({"step": "recall", "ok": False, "error": repr(e)})
                    failed += 1
                    if first:
                        return 2
                first = False
                continue
            for arm in build_arms(spec, prod, cache, work):
                try:
                    info = arm.setup()
                    q = {}
                    if isinstance(arm, AneArm) and arm.mode == "plain":
                        q = arm.quality(
                            GpuArm(prod, "embed" if arm.key == "q3embed" else arm.key)
                        )
                except Exception as e:
                    emit(
                        {
                            "cell": spec,
                            "ok": False,
                            "stage": "setup",
                            "error": repr(e)[:400],
                        }
                    )
                    failed += 1
                    arm.close()
                    if first:
                        return 2
                    continue
                for conc in [int(x) for x in a.concs.split(",")]:
                    try:
                        rec = run_cell(prod, count, arm, conc, power, work)
                        rec.update(setup=info, quality=q, ok=True)
                    except Exception as e:
                        rec = {
                            "cell": f"{arm.name}:c{conc}",
                            "ok": False,
                            "error": repr(e)[:400],
                        }
                        failed += 1
                    emit(rec)
                    if first and not rec.get("ok"):
                        print("first cell failed; exiting", file=sys.stderr)
                        arm.close()
                        return 2
                    first = False
                arm.close()
        for cmd in a.after:
            argv_after = [
                x.format(url=url, work=str(work), out=str(out)) for x in cmd.split()
            ]
            emit({"step": "after", "cmd": argv_after[:3]})
            rc = subprocess.run(argv_after, check=False, timeout=1500).returncode
            if rc:
                emit({"step": "after", "ok": False, "rc": rc})
                failed += 1
        emit({"complete": True, "failed": failed})
        return 1 if failed else 0
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        with contextlib.suppress(Exception):
            proc.wait(30)


if __name__ == "__main__":
    raise SystemExit(main())
