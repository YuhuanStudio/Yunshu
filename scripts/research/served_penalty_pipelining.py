"""Served decode tok/s of a sampled non-thinking request with the model's sampling defaults (the gateway resolves presence_penalty 1.5 for a Qwen
non-thinking request) against the same request with presence_penalty = 0 (ISSUES_1130 C31: the default penalty keeps a non-drafting row off the
pipelined step).

    gpuq submit --label X --priority 8 --mem-gb 14 -- python scripts/research/served_penalty_pipelining.py MODEL --out OUT.json [--draft off] [--reps 3]

One server, a warm-up request, then REPS interleaved pairs (default, presence_penalty 0), each with its own prompt tag so nothing is served
from the prefix cache. tok/s = streamed content chunks after the first / time between first and last chunk. Fails closed on an HTTP error or a
stream without chunks. The server log's `not pipelined` lines are copied into the JSON."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

PROMPT = "Write a long, detailed essay about the history of the printing press and its effect on science. Do not stop early."


def stream(url: str, model: str, tag: str, extra: dict) -> float:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": f"[{tag}] {PROMPT}"}],
        "max_tokens": 200,
        "stream": True,
        "enable_thinking": False,
        **extra,
    }
    req = urllib.request.Request(
        url + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    stamps: list[float] = []
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            delta = json.loads(line[5:])["choices"][0].get("delta", {})
            if delta.get("content"):
                stamps.append(time.perf_counter())
    if len(stamps) < 20:
        raise RuntimeError(f"stream of {tag} carried {len(stamps)} chunks")
    return (len(stamps) - 1) / (stamps[-1] - stamps[0])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--port", type=int, default=18991)
    ap.add_argument(
        "--draft",
        default=None,
        help="YUNSHU_DRAFT value (default: the engine's own choice)",
    )
    a = ap.parse_args()
    out = Path(a.out)
    log_path = out.with_suffix(".server.log")
    env = dict(
        os.environ,
        YUNSHU_AUTH_DISABLED="1",
        YUNSHU_APC_DISK="0",
        YUNSHU_HOST="127.0.0.1",
        YUNSHU_CONSOLE="0",
    )
    if a.draft:
        env["YUNSHU_DRAFT"] = a.draft
    log = open(log_path, "w")  # noqa: SIM115
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "yunshu_cli",
            "serve",
            "--model",
            a.model,
            "--port",
            str(a.port),
            "--no-console",
        ],
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    url = f"http://127.0.0.1:{a.port}"
    try:
        for _ in range(1800):
            try:
                urllib.request.urlopen(url + "/v1/models", timeout=2)
                break
            except Exception:  # noqa: BLE001
                if proc.poll() is not None:
                    raise RuntimeError(
                        f"server exited rc={proc.returncode}: {log_path.read_text()[-400:]}"
                    ) from None
                time.sleep(1)
        else:
            raise RuntimeError("server not ready")
        stream(url, a.model, "warm", {})
        res: dict = {"default": [], "presence0": []}
        for i in range(a.reps):
            res["default"].append(round(stream(url, a.model, f"d{i}", {}), 2))
            res["presence0"].append(
                round(stream(url, a.model, f"p{i}", {"presence_penalty": 0.0}), 2)
            )
            print("PAIR", i, res["default"][-1], res["presence0"][-1], flush=True)
        for k in ("default", "presence0"):
            res[k + "_median"] = statistics.median(res[k])
        res["default_over_presence0"] = round(
            res["default_median"] / res["presence0_median"], 4
        )
        res["draft"] = a.draft
        res["model"] = a.model
        res["not_pipelined"] = sorted(
            {
                ln.split("not pipelined", 1)[1].strip()
                for ln in log_path.read_text().splitlines()
                if "not pipelined" in ln
            }
        )
        out.write_text(json.dumps(res, indent=1))
        print(json.dumps(res), flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(30)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
