"""Old CLI eval against the new CLI eval on one served model (same items, temperature 0).

    svc_eval_ab.py --old-tree PATH --new-tree PATH --model PATH --port 18991 --out result.json

Serves the model from the NEW tree, runs `yunshu eval all` of the old tree (its own HTTP loop) and of the new
tree (the /v1/evals runner), and compares the accuracy and correct count per benchmark. HumanEval is reported
but not compared: the old CLI graded it by whitespace-stripped equality with the reference solution, the new one
runs the item's tests.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request

# the code sandbox (srt + node) the HumanEval grader runs in
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from yunshu_verify import paths as host  # noqa: E402  (machine paths: one source)
SRT_PATH = f"{host.SRT_BIN}:/opt/homebrew/bin:"
SAME = ("MMLU", "GSM8K", "HellaSwag", "TruthfulQA")


def free_port(lo: int = 18990, hi: int = 18998) -> int:
    """First port in the allowed range nobody listens on (a stale server there must never be graded)."""
    import socket

    for port in range(lo, hi + 1):
        with socket.socket() as sock:
            try:
                sock.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise SystemExit(f"no free port in {lo}-{hi}")


def cli(tree: str, url: str, sample: int, home: str) -> dict:
    env = {
        **os.environ,
        "PYTHONPATH": f"{tree}/python",
        "HOME": home,
        "PATH": SRT_PATH + os.environ.get("PATH", ""),
    }
    out = subprocess.run(
        [
            sys.executable,
            "-m",
            "yunshu_cli",
            "--json",
            "eval",
            "--url",
            url,
            "--sample",
            str(sample),
            "all",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=3600,
    )
    print(out.stderr[-2000:], flush=True)
    print("CLI stdout:", out.stdout[:1500], flush=True)
    start = out.stdout.find("{")
    doc = json.JSONDecoder().raw_decode(out.stdout[start:])[0]
    if "results" not in doc:
        raise RuntimeError(f"eval produced no results: {doc}")
    return doc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--old-tree", required=True)
    ap.add_argument("--new-tree", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument(
        "--port", type=int, default=0, help="0 = first free port of 18990-18998"
    )
    ap.add_argument("--home", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sample", type=int, default=50)
    a = ap.parse_args()
    a.port = a.port or free_port()
    url = f"http://127.0.0.1:{a.port}"
    env = {
        **os.environ,
        "PYTHONPATH": f"{a.new_tree}/python",
        "HOME": a.home,
        "PATH": SRT_PATH + os.environ.get("PATH", ""),
    }
    server = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import faulthandler, runpy, signal, sys;"
            "faulthandler.register(signal.SIGUSR1, all_threads=True);"
            "sys.argv = ['yunshu_cli'] + sys.argv[1:];"
            "runpy.run_module('yunshu_cli', run_name='__main__')",
            "serve",
            "-m",
            a.model,
            "--port",
            str(a.port),
            "--no-console",
        ],
        env=env,
    )
    try:
        deadline = time.time() + 900
        while True:
            try:
                with urllib.request.urlopen(f"{url}/health", timeout=2) as r:
                    if r.status == 200 and server.poll() is None:
                        break
            except OSError:
                pass
            if server.poll() is not None or time.time() > deadline:
                print("server did not come up")
                return 1
            time.sleep(2)
        old = cli(a.old_tree, url, a.sample, a.home)
        try:
            new = cli(a.new_tree, url, a.sample, a.home)
        except Exception:
            # a hung gateway: dump every thread's stack into the job log before it is stopped
            import signal

            server.send_signal(signal.SIGUSR1)
            time.sleep(3)
            raise
    finally:
        server.terminate()
        try:
            server.wait(60)
        except subprocess.TimeoutExpired:
            server.kill()
    by = lambda d: {r["benchmark"]: r for r in d["results"]}  # noqa: E731
    o, n = by(old), by(new)
    fails = []
    rows = {}
    for name in sorted(set(o) | set(n)):
        rows[name] = {"old": o.get(name), "new": n.get(name)}
        if name in SAME and (
            name not in o
            or name not in n
            or o[name]["correct"] != n[name]["correct"]
            or o[name]["total"] != n[name]["total"]
        ):
            fails.append(name)
        print(
            name,
            "old",
            o.get(name, {}).get("correct"),
            "/",
            o.get(name, {}).get("total"),
            "new",
            n.get(name, {}).get("correct"),
            "/",
            n.get(name, {}).get("total"),
            "errored",
            n.get(name, {}).get("errored"),
            flush=True,
        )
    with open(a.out, "w") as f:
        json.dump({"rows": rows, "failed": fails}, f, indent=1)
    print("complete" if not fails else f"MISMATCH {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
