"""Kernel list and GPU time per decoded token of a running server, Yunshu or oMLX alike (GPU; submit through gpuq).

    DYLD_INSERT_LIBRARIES=.../libmetalrt_trace6.dylib python step_kernels_server.py --engine yunshu|omlx --model DIR --out OUT.json

One server per run (an isolated HOME, killed with SIGKILL on exit) with ``capture_injector/sitecustomize.py`` on its PYTHONPATH. One greedy
stream of a code prompt decodes alone; after ``--after`` tokens the injector opens an 80 ms capture window inside the server. The
tokens that arrived inside the window (the stream's chunk times, one chunk per token) divide the window's dispatch dump and the
per-kernel GPU-time profile, so the result is per token and comparable between engines: dispatches per token, kernels by name
(count and GPU microseconds per token). Fails closed: no window, no tokens inside it, an empty dump or a dead server is an error.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent


def parse_dump(text: str) -> collections.Counter:
    """Kernel name -> dispatches of a ``metalrt_cap_dump`` text (``name<TAB>grid<TAB>...`` per line)."""
    names: collections.Counter = collections.Counter()
    for line in text.splitlines():
        if line.strip():
            names[line.split("\t", 1)[0]] += 1
    return names


def tokens_in(window: dict, tokens_per_s: float) -> float:
    """Tokens decoded inside the capture window: the window's length at the engine's measured decode rate (a stream chunk is not
    one token on every server, so the chunk times are not counted)."""
    return (window["t1"] - window["t0"]) * tokens_per_s


def per_token(names: collections.Counter, profile: dict, tokens: float) -> dict:
    """Per-token kernel table: dispatches and GPU microseconds per token, by kernel name, largest GPU time first."""
    gpu = {r["name"]: r for r in profile.get("top", [])}
    rows = []
    for name in set(names) | set(gpu):
        rows.append(
            {
                "name": name,
                "dispatches_per_token": names.get(name, 0) / tokens,
                "gpu_us_per_token": gpu.get(name, {}).get("total_us", 0.0) / tokens,
            }
        )
    rows.sort(key=lambda r: -r["gpu_us_per_token"])
    return {
        "tokens": tokens,
        "dispatches_per_token": sum(names.values()) / tokens,
        "gpu_us_per_token": sum(r["gpu_us_per_token"] for r in rows),
        "kernels": rows,
    }


def descendants(root: int) -> list[int]:
    """``root`` and every process below it (the server may run its engine in a child)."""
    table = subprocess.run(
        ["ps", "-A", "-o", "pid=,ppid="],
        capture_output=True,
        text=True,
        errors="replace",
    ).stdout.split()
    kids: dict[int, list[int]] = {}
    for pid, ppid in zip(table[::2], table[1::2], strict=True):
        kids.setdefault(int(ppid), []).append(int(pid))
    out, todo = [], [root]
    while todo:
        pid = todo.pop()
        out.append(pid)
        todo += kids.get(pid, [])
    return out


def stream(url: str, model: str, prompt: str, max_tokens: int, times: list, ready):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        url + "/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            for raw in resp:
                line = raw.decode().strip()
                if not line.startswith("data:") or line.endswith("[DONE]"):
                    continue
                d = json.loads(line[5:])
                for ch in d.get("choices") or []:
                    if (ch.get("delta") or {}).get("content"):
                        times.append(time.perf_counter())
                        if len(times) == ready[0]:
                            ready[1].set()
    finally:
        ready[1].set()


def run(args) -> dict:
    sys.path.insert(0, str(HERE))
    import omlx_gap_bench as bench

    work = Path(tempfile.mkdtemp(prefix="stepcap-", dir=args.work_dir))
    cap = work / "cap"
    cap.mkdir()
    env_kv = [
        f"STEPCAP_DIR={cap}",
        f"STEPCAP_WINDOW_MS={args.window_ms}",
        f"PYTHONPATH={HERE / 'capture_injector'}:{args.pythonpath}"
        if args.pythonpath
        else f"PYTHONPATH={HERE / 'capture_injector'}",
        f"DYLD_INSERT_LIBRARIES={args.interposer}",
    ]
    ns = argparse.Namespace(
        engine=args.engine,
        model=args.model,
        mode="off",
        drafter=None,
        set=args.set,
        env=env_kv + (args.env or []),
        port=args.port,
        yunshu_bin=args.yunshu_bin,
        omlx_bin=args.omlx_bin,
    )
    server, name = bench.build_server(ns, work)
    url = f"http://127.0.0.1:{args.port}"
    try:
        server.start()
        bench.stream_cell(url, name, bench.PROSE, 64, 600)  # warm up
        rate = bench.stream_cell(url, name, bench.CODE, 600, 600)
        tps = (rate["tokens"] - 1) / (rate["last"] - rate["first"])
        times: list[float] = []
        ready = (1 << 30, threading.Event())
        th = threading.Thread(
            target=stream,
            args=(url, name, bench.CODE, 1000, times, ready),
            daemon=True,
        )
        th.start()
        t_start = time.perf_counter()
        while len(times) < 5 and time.perf_counter() - t_start < 120:
            time.sleep(0.05)
        if len(times) < 5:
            raise RuntimeError("the stream did not start")
        time.sleep(args.after_s)
        foot = ""
        for pid in descendants(server.proc.pid):
            foot += subprocess.run(
                ["footprint", "-p", str(pid)],
                capture_output=True,
                text=True,
                timeout=60,
            ).stdout
        (cap / "footprint.txt").write_text(foot)
        vm = ""
        for pid in descendants(server.proc.pid):
            vm += subprocess.run(
                ["vmmap", "-w", str(pid)], capture_output=True, text=True, timeout=300
            ).stdout
        (cap / "vmmap.txt").write_text(vm)
        out_vmmap = str(cap / "vmmap.txt")
        (cap / "trigger").write_text("1")
        for _ in range(600):
            if (cap / "profile.json").exists() and (
                cap / "profile.json"
            ).stat().st_size:
                break
            if server.proc.poll() is not None:
                raise RuntimeError("server died during the capture")
            time.sleep(0.5)
        time.sleep(0.5)
        window = json.loads((cap / "window.json").read_text())
        dump = (cap / "dump.txt").read_text()
        profile = json.loads((cap / "profile.json").read_text())
        n_tok = tokens_in(window, tps)
        names = parse_dump(dump)
        profile_error = profile.pop(
            "error", None
        )  # a replay can hang the GPU on an unusual kernel: the busy window and the dump remain
        if not names or n_tok < 3:
            raise RuntimeError(
                f"capture unusable: dispatches={sum(names.values())} tokens={n_tok} profile={str(profile)[:200]}"
            )
        out = per_token(names, profile, n_tok)
        out["window"] = window
        busy = json.loads((cap / "busy.json").read_text())
        out["busy_window"] = {
            "seconds": busy["t1"] - busy["t0"],
            "tokens": (busy["t1"] - busy["t0"]) * tps,
            "metalrt": json.loads(busy["busy"]),
        }
        m = out["busy_window"]["metalrt"]
        print("BUSY", json.dumps({k: m[k] for k in list(m)[:12]}), flush=True)
        out["tokens_per_s"] = tps
        out["engine"] = args.engine
        out["profile_error"] = profile_error
        wanted = [
            kv.split("=", 1)[1]
            for kv in (args.env or [])
            if kv.startswith("STEPCAP_FLAGS=")
        ]
        applied = (
            (cap / "flags.log").read_text().split()
            if (cap / "flags.log").exists()
            else []
        )
        expected = [x for x in (wanted[0].split(";") if wanted else []) if x]
        out["flags_applied"] = applied
        if len(applied) != len(expected):
            raise RuntimeError(
                f"patch flags not all applied: wanted {expected}, applied {applied}"
            )
        out["footprint"] = (cap / "footprint.txt").read_text()
        out["vmmap_file"] = out_vmmap
        return out
    finally:
        server.stop()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["yunshu", "omlx"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--after-s", type=float, default=1.5)
    ap.add_argument("--window-ms", type=int, default=150)
    ap.add_argument("--port", type=int, default=18992)
    ap.add_argument("--set", action="append")
    ap.add_argument("--env", action="append")
    ap.add_argument("--pythonpath", default="", help="extra PYTHONPATH of the server")
    ap.add_argument(
        "--interposer",
        default=os.environ.get("DYLD_INSERT_LIBRARIES", ""),
    )
    ap.add_argument("--yunshu-bin", required=False, default="")
    ap.add_argument("--omlx-bin", required=False, default="")
    ap.add_argument("--work-dir", default=tempfile.gettempdir())
    args = ap.parse_args()
    if "metalrt_trace" not in args.interposer:
        print(
            "FAIL: --interposer / DYLD_INSERT_LIBRARIES must be libmetalrt_trace6",
            file=sys.stderr,
        )
        return 2
    try:
        res = run(args)
    except Exception as e:  # noqa: BLE001
        print(f"FAIL: {e}", file=sys.stderr)
        return 1
    Path(args.out).write_text(json.dumps(res, indent=1))
    print(
        f"{args.engine}: dispatches/token {res['dispatches_per_token']:.1f}  gpu us/token {res['gpu_us_per_token']:.0f}  tokens {res['tokens']}",
        flush=True,
    )
    for r in res["kernels"][:25]:
        print(
            f"  {r['dispatches_per_token']:7.2f} disp  {r['gpu_us_per_token']:8.1f} us  {r['name']}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
