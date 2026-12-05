"""Where a served model's memory goes: macOS ``footprint`` of the server process after load and after each request kind (GPU; submit through gpuq).

    python server_footprint.py --engine yunshu|omlx --model DIR [--env K=V]... [--mode off|mtp] --out OUT.json

Starts the same server as omlx_gap_bench (one isolated HOME, SIGKILLed on exit), takes a footprint snapshot of every process of the
server's tree after load, after a 64-token warm-up, a 1024-token generation and four concurrent 384-token generations, and prints
the categories (dirty + clean, GiB) of the largest process. Fails closed: a missing footprint or a dead server exits nonzero.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

_UNIT = {"B": 1, "KB": 1 << 10, "MB": 1 << 20, "GB": 1 << 30, "TB": 1 << 40}
_ROW = re.compile(
    r"^\s*([\d.]+ \w+)\s+([\d.]+ \w+)\s+([\d.]+ \w+)\s+(\d+)\s+(.+?)\s*$", re.M
)


def to_bytes(text: str) -> int:
    value, unit = text.split()
    return int(float(value) * _UNIT[unit])


def parse_footprint(out: str) -> dict[str, dict[str, int]]:
    """Category -> {dirty, clean, reclaimable} bytes from ``footprint -p`` output (TOTAL included)."""
    cats = {}
    for dirty, clean, recl, _regions, name in _ROW.findall(out):
        cats[name] = {
            "dirty": to_bytes(dirty),
            "clean": to_bytes(clean),
            "reclaimable": to_bytes(recl),
        }
    if "TOTAL" not in cats:
        raise ValueError("no TOTAL row in the footprint output")
    return cats


def tree(pid: int) -> list[int]:
    out = subprocess.run(
        ["pgrep", "-P", str(pid)], capture_output=True, text=True
    ).stdout.split()
    pids = [pid]
    for child in out:
        pids += tree(int(child))
    return pids


def snapshot(pid: int) -> dict:
    best: dict | None = None
    for p in tree(pid):
        r = subprocess.run(
            ["footprint", "-p", str(p)], capture_output=True, text=True, timeout=120
        )
        if r.returncode != 0:
            continue
        cats = parse_footprint(r.stdout)
        total = cats["TOTAL"]["dirty"] + cats["TOTAL"]["clean"]
        if best is None or total > best["total"]:
            best = {"pid": p, "total": total, "cats": cats}
    if best is None:
        raise RuntimeError("footprint failed for every process of the server")
    return best


def sample_loop(server, stop: threading.Event, log: list, period: float = 1.0) -> None:
    """Footprint total of the server's tree every ``period`` s (the load transient a post-load snapshot misses)."""
    t0 = time.time()
    while not stop.wait(period):
        if server.proc is None or server.proc.poll() is not None:
            continue
        try:
            snap = snapshot(server.proc.pid)
        except Exception:  # noqa: BLE001 - the process may be starting or exiting
            continue
        swap = subprocess.run(
            ["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True
        ).stdout.split()
        log.append(
            {
                "t": round(time.time() - t0, 1),
                "total_gib": round(snap["total"] / (1 << 30), 2),
                "swap_used": swap[5] if len(swap) > 5 else None,
            }
        )


def show(label: str, snap: dict) -> None:
    gib = 1 << 30
    print(
        f"== {label}: pid {snap['pid']} total {snap['total'] / gib:.1f} GiB", flush=True
    )
    rows = sorted(
        snap["cats"].items(),
        key=lambda kv: -(kv[1]["dirty"] + kv[1]["clean"]),
    )
    for name, v in rows[:8]:
        if name != "TOTAL":
            print(
                f"   {name:32s} dirty {v['dirty'] / gib:6.2f} clean {v['clean'] / gib:6.2f} GiB",
                flush=True,
            )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["yunshu", "omlx"], default="yunshu")
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", choices=["off", "mtp", "dflash"], default="mtp")
    ap.add_argument("--drafter")
    ap.add_argument("--set", action="append")
    ap.add_argument("--env", action="append")
    ap.add_argument("--port", type=int, default=18992)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    here = Path(__file__).resolve().parent
    spec = importlib.util.spec_from_file_location(
        "omlx_gap_bench", here / "omlx_gap_bench.py"
    )
    bench = importlib.util.module_from_spec(spec)
    sys.modules["omlx_gap_bench"] = bench
    spec.loader.exec_module(bench)
    sys.path.insert(0, str(here.parents[1] / "python"))
    from yunshu_verify import paths as host

    args.yunshu_bin = str(Path(host.MAIN_CHECKOUT) / ".venv" / "bin" / "yunshu")
    args.omlx_bin = str(host.BUILD_ROOT / "venvs/omlx-dev/bin/omlx")
    work = Path(tempfile.mkdtemp(prefix="srvfoot-", dir=host.BUILD_ROOT / "tmp"))
    server, name = bench.build_server(args, work)
    url = f"http://127.0.0.1:{args.port}"
    snaps: dict = {}
    stop = threading.Event()
    timeline: list = []
    sampler = threading.Thread(
        target=sample_loop, args=(server, stop, timeline), daemon=True
    )
    sampler.start()
    try:
        server.start()
        snaps["load"] = snapshot(server.proc.pid)
        show("after load", snaps["load"])
        bench.stream_cell(url, name, bench.PROSE, 64, 600)
        snaps["warm"] = snapshot(server.proc.pid)
        show("after warm-up", snaps["warm"])
        bench.stream_cell(url, name, bench.CODE, 1024, 900)
        snaps["code1k"] = snapshot(server.proc.pid)
        show("after code 1024", snaps["code1k"])
        ts = [
            threading.Thread(
                target=bench.stream_cell, args=(url, name, bench.MIX[i], 384, 900)
            )
            for i in range(4)
        ]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        snaps["c4"] = snapshot(server.proc.pid)
        show("after 4 concurrent", snaps["c4"])
    finally:
        stop.set()
        server.stop()
    if timeline:
        top = max(timeline, key=lambda r: r["total_gib"])
        print(
            f"== timeline: {len(timeline)} samples, peak {top['total_gib']} GiB at t={top['t']} s, swap used {top['swap_used']}"
        )
        print(
            "   "
            + " ".join(
                f"{r['t']:.0f}s:{r['total_gib']:.0f}"
                for r in timeline[:: max(1, len(timeline) // 40)]
            )
        )
    snaps["timeline"] = timeline
    Path(args.out).write_text(json.dumps(snaps, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
