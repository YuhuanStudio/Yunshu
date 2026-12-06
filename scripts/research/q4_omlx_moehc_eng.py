"""Engagement and per-width step-cost check for the Qwen4 oMLX verify paths (YUNSHU_QWEN4_OMLX_DECODE), MTP, 1 row.

    python scripts/research/q4_omlx_moehc_eng.py --python PY --snapshot SNAP/python --model DIR --flag on|off --out FILE

Serves the snapshot's python/ directory (PYTHONPATH) with YUNSHU_DRAFT=mtp and the flag set, one warm request and one
code1k request at 1 row (greedy, thinking off, as omlx_gap_bench does), then SIGKILLs the server and writes the
qwen4_omlx_counters, ENGAGEMENT FAIL, Kernel fallback and 'Round driver draft cost' (per-width step ms) lines of the
server log to FILE. Fails closed: flag on with no window-MoE call after the MTP request exits 2; any run failure exits 1.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import omlx_gap_bench as bench  # noqa: E402

KEEP = (
    "qwen4_omlx_counters",
    "ENGAGEMENT FAIL",
    "Kernel fallback",
    "Round driver draft cost",
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--python", required=True)
    ap.add_argument(
        "--snapshot", required=True, help="directory holding the python/ package"
    )
    ap.add_argument("--model", required=True)
    ap.add_argument("--flag", choices=("on", "off"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=18993)
    args = ap.parse_args()
    out = Path(args.out)
    work = out.parent / f"work-{args.flag}"
    (work / "home").mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("YUNSHU_")}
    env.update(
        HOME=str(work / "home"),
        PYTHONPATH=args.snapshot,
        YUNSHU_DRAFT="mtp",
        YUNSHU_QWEN4_OMLX_DECODE="1" if args.flag == "on" else "0",
    )
    model = Path(args.model)
    cmd = [
        args.python,
        "-m",
        "yunshu_cli",
        "serve",
        "-m",
        str(model),
        "--port",
        str(args.port),
    ]
    server = bench.Server(cmd, env, work / "server.log", args.port)
    url = f"http://127.0.0.1:{args.port}"
    fail = None
    tps = None
    try:
        server.start()
        bench.stream_cell(
            url, model.name, "Hello.", 64, 600
        )  # warm: compile and first shapes
        cell = bench.stream_cell(url, model.name, bench.CODE, 1024, 900)
        if cell["finish"] != "stop" and cell["tokens"] < 0.95 * 1024:
            raise RuntimeError(f"short completion {cell['tokens']} of 1024")
        tps = round(bench.decode_tps(cell["first"], cell["last"], cell["tokens"]), 2)
    except Exception as exc:  # noqa: BLE001 - reported and exits nonzero below
        fail = repr(exc)
    finally:
        server.stop()
    lines = [
        ln
        for ln in server.log.read_text(errors="replace").splitlines()
        if any(key in ln for key in KEEP)
    ]
    counters = [ln for ln in lines if "qwen4_omlx_counters" in ln]
    m = re.search(r"moe_window=(\d+)", counters[-1]) if counters else None
    moe_window = int(m.group(1)) if m else 0
    status = f"flag={args.flag} code1k_decode_tps={tps} run_error={fail} moe_window_last={moe_window}"
    if args.flag == "on" and fail is None and moe_window == 0:
        status += " ENGAGEMENT FAIL"
    out.write_text("\n".join([status, *lines]) + "\n")
    print(status, flush=True)
    if fail is not None:
        return 1
    if args.flag == "on" and moe_window == 0:
        print("ENGAGEMENT FAIL: flag on, window-MoE never ran", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
