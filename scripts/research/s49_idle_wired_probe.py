"""SPEC-49 served measurement: the idle beat's wired-limit raise vs request admission, and the beat
hold's effect on follow-up first-token latency. Runs INSIDE a gpuq job.

    s49_idle_wired_probe.py MODEL --checkout PATH --arm NAME --out DIR [--port 18994] [--reps 20]

Serves one `yunshu serve` from --checkout (that checkout's .venv/bin/yunshu, PYTHONPATH pinned to
its python/), then runs iterations of:

    warm request (non-stream, 1 token) -> drain -> idle gap -> probe request (stream; TTFT = time to
    the first content delta) -> 33 s idle, so the trim releases the wired limit and the next
    iteration's first beat starts from a released state (production after an idle trim).

Phases:
  arrival_uniform   gap ~ U(0.1, 1.5) s, 20 reps  — SPEC-49: a request arriving 0-1.5 s after a drain
  arrival_targeted  gap = 1.05 s, 20 reps         — lands inside the first beat's raise window (the
                                                    beat fires 1.0 s after the drain; the raise took
                                                    100-260 ms measured 2026-12-16)
  gap_ladder        gap in {2, 5, 10} s x 15 reps — SPEC-49 outcome 3: follow-up first-token latency
                                                    after 2-10 s idle, with and without the beat hold

One JSON line per iteration, per phase and per loading heartbeat on stdout; the server log (with
its "wired limit raised" and "Memory admission" lines) goes to --out/server.log for the
correlation; peak/footprint from /v1/yunshu/memory per phase. Every iteration is one gpuq_pause timed sample: a serving-gate pause
that overlapped it is re-run, never reported (fails closed after 5 attempts). kill -9 on exit.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import os
import random
import signal
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

PROMPT = "Reply with one word: ok."
GIB = 1 << 30


def _post(url: str, body: dict, stream: bool):
    req = urllib.request.Request(
        url + "/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    # the socket timeout also covers a serving-gate pause mid-request (the job is SIGSTOPped, the
    # wall clock keeps running); a genuinely hung server trips gpuq's stall guard instead
    return urllib.request.urlopen(req, timeout=900)


def _load_gpuq_pause(checkout: Path):
    """The sanctioned pause-aware sample wrapper (scripts/dev/gpuq_pause.py). Inside a gpuq job the
    daemon sets GPUQ_PAUSE_FILE and a sample that overlapped a pause is re-run; outside gpuq nothing
    is ever paused and the loader's None makes run_timed a plain call."""
    for cand in (
        checkout / "scripts" / "dev" / "gpuq_pause.py",
        Path(__file__).resolve().parent / "dev" / "gpuq_pause.py",
        Path(__file__).resolve().parents[1] / "dev" / "gpuq_pause.py",
    ):
        if cand.exists():
            spec = importlib.util.spec_from_file_location("_s49_gpuq_pause", cand)
            if spec is None or spec.loader is None:
                return None
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    return None


def _complete(url: str, model_id: str, max_tokens: int) -> float:
    """One non-streaming request; returns (end - start) seconds."""
    t0 = time.time()
    body = {
        "model": model_id,
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "enable_thinking": False,
    }
    with _post(url, body, stream=False) as resp:
        json.load(resp)
    return time.time() - t0


def _ttft(url: str, model_id: str, max_tokens: int) -> tuple[float | None, float]:
    """One streaming request; returns (TTFT to the first content delta, total seconds) or (None, total)."""
    t0 = time.time()
    body = {
        "model": model_id,
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "enable_thinking": False,
    }
    ttft: float | None = None
    with _post(url, body, stream=True) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[len("data:"):].strip()
            if payload == "[DONE]":
                break
            try:
                chunk = json.loads(payload)
            except json.JSONDecodeError:
                continue
            choices = chunk.get("choices") or []
            if not choices:
                continue
            delta = (choices[0].get("delta") or {}).get("content")
            if delta and ttft is None:
                ttft = time.time() - t0
    return ttft, time.time() - t0


def _mem(url: str) -> dict:
    with urllib.request.urlopen(url + "/v1/yunshu/memory", timeout=30) as r:
        j = json.load(r)
    mlx, proc = j.get("mlx") or {}, j.get("process") or {}
    return {
        "active_gib": round((mlx.get("active_bytes") or 0) / GIB, 3),
        "cache_gib": round((mlx.get("cache_bytes") or 0) / GIB, 3),
        "peak_gib": round((mlx.get("peak_bytes") or 0) / GIB, 3),
        "footprint_gib": round((proc.get("footprint_bytes") or 0) / GIB, 3),
    }


def _phase_stats(recs: list[dict]) -> dict:
    ttfts = [r["ttft_s"] for r in recs if r["ttft_s"] is not None]
    if not ttfts:
        return {"n": len(recs), "ttft": None}
    ttfts_sorted = sorted(ttfts)
    p90 = ttfts_sorted[min(len(ttfts_sorted) - 1, int(round(0.9 * len(ttfts_sorted))) - 1)]
    return {
        "n": len(recs),
        "n_with_ttft": len(ttfts),
        "ttft_min": round(min(ttfts), 4),
        "ttft_med": round(statistics.median(ttfts), 4),
        "ttft_p90": round(p90, 4),
        "ttft_max": round(max(ttfts), 4),
        "ttft_mean": round(statistics.fmean(ttfts), 4),
    }


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--checkout", required=True, help="checkout whose .venv/bin/yunshu serves")
    ap.add_argument("--code-dir", default=None,
                    help="the served code's python/ (a frozen snapshot); default <checkout>/python")
    ap.add_argument("--arm", required=True, help="label for this arm in every JSON line")
    ap.add_argument("--out", required=True, help="output directory (server.log, iterations.jsonl, summary.json)")
    ap.add_argument("--port", type=int, default=18994)
    ap.add_argument("--reps", type=int, default=20, help="reps per arrival phase")
    ap.add_argument("--ladder-reps", type=int, default=15, help="reps per gap in the ladder")
    ap.add_argument("--gaps", default="2,5,10", help="comma-separated idle gaps for the ladder (s)")
    ap.add_argument("--target-gap", type=float, default=1.05, help="fixed gap for the targeted phase (s)")
    ap.add_argument("--trim-wait", type=float, default=33.0,
                    help="idle wait after each iteration (s): the 30 s trim plus margin, so the next "
                         "iteration's first beat starts from a released limit")
    ap.add_argument("--max-wait", type=float, default=900.0, help="server-ready deadline (s)")
    a = ap.parse_args(argv)

    checkout = Path(a.checkout).resolve()
    bin_path = checkout / ".venv" / "bin" / "yunshu"
    if not bin_path.exists():
        print(f"no {bin_path}", file=sys.stderr)
        return 2
    code_dir = Path(a.code_dir).resolve() if a.code_dir else checkout / "python"
    if not (code_dir / "yunshu_engine").is_dir():
        print(f"no yunshu_engine under {code_dir}", file=sys.stderr)
        return 2
    gpuq_pause = _load_gpuq_pause(checkout)
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "server.log"
    iter_path = out / "iterations.jsonl"

    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("ANTHROPIC_", "OPENAI_", "YUNSHU_"))
    }
    # an isolated HOME/YUNSHU_HOME (the s29 job convention): the real one is picked up by the
    # server, whose key_store then holds the resident console's stored keys and answers 401 to
    # the probe's bare requests — measured 12-16, both arms burned their whole ready window on it
    home = out / "home"
    home.mkdir(parents=True, exist_ok=True)
    env.update(
        HF_HUB_OFFLINE="1",
        NO_PROXY="127.0.0.1",
        PYTHONPATH=str(code_dir),
        HOME=str(home),
        YUNSHU_HOME=str(home / ".yunshu"),
        YUNSHU_CONSOLE="0",
        YUNSHU_APC_DISK="0",
        YUNSHU_LOG_LEVEL="INFO",
    )
    url = f"http://127.0.0.1:{a.port}"
    random.seed(49)

    with open(log_path, "wb") as logf, open(iter_path, "w") as iterf:

        def emit(rec: dict) -> None:
            rec = {"arm": a.arm, **rec}
            line = json.dumps(rec)
            print(line, flush=True)
            iterf.write(line + "\n")
            iterf.flush()

        proc = subprocess.Popen(
            [str(bin_path), "serve", "-m", a.model, "--port", str(a.port)],
            env=env,
            stdout=logf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            t0 = time.time()
            model_id = None
            last_beat = 0.0
            while True:
                if proc.poll() is not None or time.time() - t0 > a.max_wait:
                    print("server not ready", file=sys.stderr)
                    return 2
                try:
                    with urllib.request.urlopen(url + "/v1/models", timeout=10) as r:
                        model_id = json.load(r)["data"][0]["id"]
                    break
                except Exception:
                    # a loading server is silent for minutes (33 GB from an SSD under swap pressure
                    # can take tens of minutes); a heartbeat keeps the job log growing so gpuq's
                    # stall guard sees progress instead of killing a slow load
                    now = time.time()
                    if now - last_beat >= 60.0:
                        last_beat = now
                        log_bytes = log_path.stat().st_size if log_path.exists() else 0
                        print(
                            json.dumps(
                                {
                                    "arm": a.arm, "step": "loading",
                                    "wait_s": round(now - t0, 1),
                                    "server_log_bytes": log_bytes,
                                }
                            ),
                            flush=True,
                        )
                    time.sleep(2)
            emit({"step": "loaded", "model_id": model_id, "server_s": round(time.time() - t0, 1),
                  "checkout": str(checkout), "code_dir": str(code_dir), **_mem(url)})

            def one_iter(phase: str, i: int, gap_s: float) -> dict:
                warm_s = _complete(url, model_id, 1)
                time.sleep(max(0.0, gap_s))
                send_ts = time.time()
                ttft, total_s = _ttft(url, model_id, 2)
                # the trim releases the wired limit: the next iteration's first beat starts from a
                # released state, like production after an idle trim. Inside the timed sample: a
                # re-run redoes the whole cycle.
                time.sleep(a.trim_wait)
                return {
                    "phase": phase, "iter": i, "gap_s": round(gap_s, 3),
                    "ttft_s": round(ttft, 4) if ttft is not None else None,
                    "total_s": round(total_s, 4), "warm_s": round(warm_s, 4),
                    "send_ts": round(send_ts, 3),
                }

            def run_timed(fn):
                # one iteration is one timed sample: a serving-gate pause that overlapped it
                # measured the pause, not the engine — gpuq_pause re-runs it (fails closed after
                # 5 attempts); outside a gpuq job nothing is ever paused and this is a plain call
                return gpuq_pause.timed(fn) if gpuq_pause is not None else fn()

            def run_phase(phase: str, pairs: list[tuple[int, float]]) -> list[dict]:
                out: list[dict] = []
                for i, gap in pairs:
                    rec = run_timed(lambda: one_iter(phase, i, gap))
                    emit(rec)
                    out.append(rec)
                return out

            phases: dict[str, list[dict]] = {}
            phases["arrival_uniform"] = run_phase(
                "arrival_uniform",
                [(i, random.uniform(0.1, 1.5)) for i in range(a.reps)],
            )
            emit({"step": "phase_done", "phase": "arrival_uniform", **_phase_stats(phases["arrival_uniform"]), **_mem(url)})
            phases["arrival_targeted"] = run_phase(
                "arrival_targeted", [(i, a.target_gap) for i in range(a.reps)]
            )
            emit({"step": "phase_done", "phase": "arrival_targeted", **_phase_stats(phases["arrival_targeted"]), **_mem(url)})
            gaps = [float(g) for g in a.gaps.split(",") if g.strip()]
            ladder: list[dict] = []
            for g in gaps:
                ladder += run_phase("gap_ladder", [(i, g) for i in range(a.ladder_reps)])
                per = [r for r in ladder if r["gap_s"] == round(g, 3)]
                emit({"step": "ladder_done", "gap_s": g, **_phase_stats(per), **_mem(url)})
            phases["gap_ladder"] = ladder

            # the raise lines from the server log, for the admission correlation
            raises = []
            with open(log_path, errors="replace") as lf:
                for line in lf:
                    if "wired limit raised" in line or "released the wired limit" in line:
                        raises.append(line.rstrip()[:200])
            paused_total = gpuq_pause.total_paused() if gpuq_pause is not None else None
            summary = {
                "arm": a.arm,
                "checkout": str(checkout),
                "code_dir": str(code_dir),
                "model": a.model,
                "total_paused_s": (
                    round(paused_total, 1)
                    if isinstance(paused_total, float) and paused_total == paused_total
                    else None
                ),
                "phases": {name: _phase_stats(recs) for name, recs in phases.items()},
                "wired_limit_log_lines": len(raises),
                "wired_limit_log_sample": raises[:5],
                "mem": _mem(url),
            }
            with open(out / "summary.json", "w") as sf:
                json.dump(summary, sf, indent=1)
            print(json.dumps({"step": "summary", **summary}), flush=True)
            return 0
        finally:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            with contextlib.suppress(Exception):
                proc.wait(30)


def _sigexit(signum, frame):  # a job kill must still reap the server (the finally's killpg)
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _sigexit)
    signal.signal(signal.SIGINT, _sigexit)
    sys.exit(main(sys.argv[1:]))
