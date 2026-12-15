"""Per-process decode speed of one server tree across restarts (Qwen3-Omni: one start decodes at 78.6 tok/s, another at 93.6 on the same tree).

Run only through gpuq (a GPU job). For each of N restarts: start a server on the tree, warm it, run K decode requests, and log, per process and per sample, what could
explain the level: the engine's own memory ledger (GET /v1/yunshu/memory: allocator active / cache / peak, wired limit, host block), vm_stat deltas (wired / active /
inactive / compressed pages), footprint of the process, thermal state (pmset -g therm), the server's per-thread CPU% (ps -M: a decode thread near 100% is host bound;
the core TYPE (P/E) is not observable without root, so the CPU-seconds per sample stand in), and the engine's per-request step split from its log.

    python scripts/research/omni_process_variance.py --model-dir DIR --tree TREE --restarts 8 --samples 16 --out DIR [--env K=V ...]
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from yunshu_verify.pairedspeed import PROMPTS, ask  # noqa: E402
from yunshu_verify.session import SESSION_ENV  # noqa: E402
from yunshu_verify.target import Server  # noqa: E402


def run(cmd: list[str], timeout: float = 20.0) -> str:
    try:
        return subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def vm() -> dict:
    out = {}
    for line in run(["vm_stat"]).splitlines():
        m = re.match(r"(.+?):\s+(\d+)\.?$", line.strip())
        if m:
            out[m.group(1).strip()] = int(m.group(2))
    return out


def threads(pid: int) -> list[dict]:
    rows = []
    for line in run(
        ["ps", "-M", "-p", str(pid), "-o", "pid,tid,pcpu,pri,stat,utime,stime"]
    ).splitlines()[1:]:
        f = line.split()
        if len(f) >= 7:
            try:
                rows.append(
                    {"tid": f[1], "pcpu": float(f[2]), "pri": f[3], "stat": f[4]}
                )
            except ValueError:
                continue
    return sorted(rows, key=lambda r: -r["pcpu"])[:6]


def cpu_seconds(pid: int) -> float:
    t = run(["ps", "-o", "cputime=", "-p", str(pid)]).strip()
    try:
        parts = [float(x) for x in t.replace("-", ":").split(":")]
    except ValueError:
        return 0.0
    s = 0.0
    for p in parts:
        s = s * 60 + p
    return s


def ledger(client) -> dict:
    try:
        return client.get("/v1/yunshu/memory", timeout=10).json()
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"}


def snapshot(srv, client) -> dict:
    pid = srv.proc.pid
    return {
        "t": time.time(),
        "vm": vm(),
        "ledger": ledger(client),
        "threads": threads(pid),
        "cpu_s": cpu_seconds(pid),
        "therm": run(["pmset", "-g", "therm"]).strip().splitlines()[-3:],
        "footprint": run(["footprint", str(pid)], 30).strip().splitlines()[-18:],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--tree", required=True)
    ap.add_argument("--restarts", type=int, default=8)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument(
        "--env",
        action="append",
        default=[],
        help="K=V (YUNSHU_* go to the engine settings, other keys to the process environment)",
    )
    ap.add_argument(
        "--alt-env",
        action="append",
        default=[],
        help="K=V added on every ODD restart: the variant alternates with the baseline inside one job (no time-of-day confound)",
    )
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    env = dict(SESSION_ENV) | dict(kv.split("=", 1) for kv in a.env)
    results = []
    for r in range(a.restarts):
        variant = "alt" if (a.alt_env and r % 2 == 1) else "base"
        renv = env | (
            dict(kv.split("=", 1) for kv in a.alt_env) if variant == "alt" else {}
        )
        log = out / f"{a.label}-r{r}.log"
        srv = Server(Path(a.model_dir), renv, log, tree=Path(a.tree))
        t_load = time.time()
        srv.wait_ready()
        load_s = time.time() - t_load
        client, mid = srv.client(), srv.model_id
        for _ in range(2):  # warm-up, not measured
            ask(client, mid, PROMPTS["prose"], 32, min_tokens=32)
        before = snapshot(srv, client)
        samples = []
        stop = threading.Event()
        timeline = []

        def poll():
            while not stop.wait(2.0):
                timeline.append(
                    {
                        "t": time.time(),
                        "vm_wired": vm().get("Pages wired down"),
                        "cpu_s": cpu_seconds(srv.proc.pid),
                        "thr": threads(srv.proc.pid)[:2],
                    }
                )

        th = threading.Thread(target=poll, daemon=True)
        th.start()
        for i in range(a.samples):
            tag = "prose" if i % 2 == 0 else "code"  # noqa: B007
            c0, t0 = cpu_seconds(srv.proc.pid), time.time()
            x = ask(client, mid, PROMPTS[tag], a.tokens, min_tokens=a.tokens)
            samples.append(
                {
                    "tag": tag,
                    "tps": x["decode_tps"],
                    "ttft_ms": x["ttft_ms"],
                    "wall_ms": x["wall_ms"],
                    "tokens": x["completion_tokens"],
                    "cpu_s": round(cpu_seconds(srv.proc.pid) - c0, 3),
                    "t": t0,
                }
            )
        stop.set()
        th.join(timeout=5)
        after = snapshot(srv, client)
        srv.stop()
        step = []
        for line in log.read_text(errors="replace").splitlines():
            m = re.search(
                r"round driver idle: (\d+) decode steps \((\d+) pipelined\), ([\d.]+) ms in a step, ([\d.]+) ms between steps",
                line,
            )
            if m and int(m.group(1)) >= 100:
                step.append(float(m.group(3)))
        tps = [s["tps"] for s in samples if s["tps"]]
        rec = {"restart": r, "variant": variant, "load_s": round(load_s, 1), "tps_median": statistics.median(tps), "tps_cv_pct": round(100 * statistics.pstdev(tps) / statistics.mean(tps), 2),
               "samples": samples, "step_ms_per_request": step, "before": before, "after": after, "timeline": timeline}  # fmt: skip
        results.append(rec)
        (out / f"{a.label}.jsonl").write_text(
            "".join(json.dumps(x) + "\n" for x in results)
        )
        print(
            f"restart {r} [{variant}]: load {load_s:.0f}s median {rec['tps_median']:.1f} tok/s cv {rec['tps_cv_pct']}% step {statistics.median(step) if step else None} ms",
            flush=True,
        )
        time.sleep(5)
    for v in ("base", "alt"):
        med = [x["tps_median"] for x in results if x["variant"] == v]
        if med:
            print(
                f"{a.label} {v}: process medians {[round(m, 1) for m in med]} spread {100 * (max(med) / min(med) - 1):.1f}% sd {statistics.pstdev(med):.2f}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
