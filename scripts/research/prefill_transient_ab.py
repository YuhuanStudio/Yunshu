"""Serve one checkpoint from this worktree's engine, sample the process footprint, and time cold prefill at 8K and 32K.

usage: prefill_transient_ab.py MODEL PORT OUT YUNSHU_BIN [ENGINE_ROOT]
Writes OUT.json ({ready_s, load_peak, steady, workspace_log, cells[{tag, ttft_s, peak_gib, transient_gib}]}); exits nonzero
when the server dies, a request fails, or a cell has no footprint sample (no evidence = not a result).
"""

from __future__ import annotations

import sys as _hermetic_sys
from pathlib import Path as _HermeticPath

_hermetic_sys.path.insert(
    0, str(_HermeticPath(__file__).resolve().parents[2] / "python")
)
from yunshu_verify.hermetic import server_env  # noqa: E402

_hermetic_sys.path.pop(0)

import binascii
import ctypes
import json
import random
import subprocess
import sys
import threading
import time
import urllib.request

CELLS = ((8000, "8k"), (32000, "32k"), (8000, "8k-b"), (32000, "32k-b"))


def peak_in_window(
    samples: list[tuple[float, float]], a: float, b: float
) -> float | None:
    """Largest footprint sampled in ``[a, b + 0.5]``; None when nothing was sampled there."""
    found = [g for t, g in samples if a <= t <= b + 0.5]
    return max(found) if found else None


def steady_of(samples: list[tuple[float, float]], ready: float) -> float | None:
    found = [g for t, g in samples if ready + 1 < t < ready + 3]
    return min(found) if found else None


def prompt_text(words: list[str], n_tokens: int, tag: str) -> str:
    rng = random.Random(binascii.crc32(tag.encode()))  # the same prompt in every arm
    return " ".join(rng.choice(words) for _ in range(int(n_tokens * 0.75)))


class _RU(ctypes.Structure):
    _fields_ = (
        [("uuid", ctypes.c_uint8 * 16)]
        + [
            (n, ctypes.c_uint64)
            for n in (
                "user",
                "system",
                "pkg_idle",
                "int_wkups",
                "pageins",
                "wired",
                "resident",
                "phys_footprint",
            )
        ]
        + [("pad", ctypes.c_uint64 * 40)]
    )


def _footprint(pid: int) -> float:
    lib = ctypes.CDLL("/usr/lib/libproc.dylib")
    r = _RU()
    return (
        r.phys_footprint / 2**30
        if lib.proc_pid_rusage(pid, 2, ctypes.byref(r)) == 0
        else 0.0
    )


def main(argv: list[str]) -> int:
    model, port, out, binp = argv[0], int(argv[1]), argv[2], argv[3]
    log = open(out + ".server.log", "w")
    t0 = time.time()
    p = subprocess.Popen(
        [
            binp,
            "serve",
            "-m",
            model,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--set",
            "YUNSHU_APC_DISK=0",
        ],
        stdout=log,
        stderr=subprocess.STDOUT,
        env=server_env(),
    )
    samples: list[tuple[float, float]] = []
    stop = threading.Event()

    def sampler() -> None:
        while not stop.is_set():
            samples.append((round(time.time() - t0, 2), _footprint(p.pid)))
            time.sleep(0.2)

    threading.Thread(target=sampler, daemon=True).start()
    try:
        while True:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
                break
            except Exception:
                if p.poll() is not None:
                    print("server died", file=sys.stderr)
                    return 2
                time.sleep(0.5)
        ready = time.time() - t0
        words = open("/usr/share/dict/words").read().split()
        cells = []
        for n, tag in CELLS:
            body = json.dumps(
                {
                    "model": "x",
                    "messages": [
                        {
                            "role": "user",
                            "content": prompt_text(words, n, tag) + "\nSummarize.",
                        }
                    ],
                    "max_tokens": 1,
                    "temperature": 0,
                    "stream": True,
                }
            ).encode()
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                body,
                {"Content-Type": "application/json"},
            )
            s = time.time()
            a = s - t0
            first = None
            with urllib.request.urlopen(req, timeout=900) as r:
                for line in r:
                    if first is None and line.startswith(b"data:"):
                        first = time.time() - s
            b = time.time() - t0
            pk = peak_in_window(samples, a, b)
            if first is None or pk is None:
                print(
                    f"cell {tag}: no first token or no footprint sample",
                    file=sys.stderr,
                )
                return 3
            cells.append(
                {"tag": tag, "ttft_s": round(first, 3), "peak_gib": round(pk, 2)}
            )
            print(cells[-1], flush=True)

        def short(
            i: int,
        ) -> None:  # four rows decoding together: the stacked decoder layers (layer_rows) must still engage
            body = json.dumps(
                {
                    "model": "x",
                    "messages": [
                        {"role": "user", "content": f"Count from {i} to {i + 30}."}
                    ],
                    "max_tokens": 24,
                    "temperature": 0,
                }
            ).encode()
            rq = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                body,
                {"Content-Type": "application/json"},
            )
            urllib.request.urlopen(rq, timeout=300).read()

        workers = [threading.Thread(target=short, args=(i,)) for i in range(4)]
        for w in workers:
            w.start()
        for w in workers:
            w.join()
        counters = None
        for path in ("/v1/yunshu/status", "/v1/monitoring/optimizations"):
            try:
                body = json.load(
                    urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=10)
                )
                counters = body.get("optimizations")
                if counters is not None:
                    break
            except Exception:
                continue
        steady = steady_of(samples, ready)
        if steady is None:
            print("no steady sample", file=sys.stderr)
            return 4
        for c in cells:
            c["transient_gib"] = round(c["peak_gib"] - steady, 2)
        load_peak = max(g for t, g in samples if t <= ready + 1)
    finally:
        stop.set()
        p.kill()  # a server must never outlive its script
        p.wait(timeout=60)
    work = [ln.strip() for ln in open(out + ".server.log") if "prefill workspace" in ln]
    json.dump(
        {
            "ready_s": ready,
            "load_peak": load_peak,
            "steady": steady,
            "workspace_log": work[-2:],
            "counters": counters,
            "cells": cells,
        },
        open(out + ".json", "w"),
    )
    print(
        "load_peak",
        round(load_peak, 2),
        "steady",
        round(steady, 2),
        [c["transient_gib"] for c in cells],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
