"""Real-server check of ``process.compressed_bytes`` on ``GET /v1/yunshu/memory`` (per-process swap).

Serves one small model, reads the memory ledger at idle, after one ~2K-token chat request, and after a 20 s idle.
Prints ``process.compressed_bytes`` and ``process.footprint_bytes`` for each reading. Exits nonzero when the field
is missing or not an integer (fails closed, no thresholds). Run under gpuq (MLX): the model is served on port 18995.
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import apc_restart_probe as arp  # noqa: E402
import prompt_len  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from yunshu_verify import paths as host  # noqa: E402

PORT = 18995
CTX_TOKENS = 2048
IDLE_SECONDS = 20


class ProbeError(RuntimeError):
    """The ledger reading lacks an integer process field."""


def extract_process_bytes(resp: dict, key: str) -> int:
    """``resp["process"][key]`` as an int; fails closed (ProbeError) when missing, None or not an integer."""
    proc = resp.get("process") if isinstance(resp, dict) else None
    value = proc.get(key) if isinstance(proc, dict) else None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ProbeError(f"process.{key} missing or not an integer: {value!r}")
    return value


def read_memory(port: int, timeout: float = 60) -> dict:
    with urllib.request.urlopen(
        f"http://127.0.0.1:{port}/v1/yunshu/memory", timeout=timeout
    ) as r:
        return json.load(r)


def reading(port: int, label: str) -> int:
    resp = read_memory(port)
    compressed = extract_process_bytes(resp, "compressed_bytes")
    footprint = extract_process_bytes(resp, "footprint_bytes")
    print(
        f"[{label}] process.compressed_bytes={compressed} process.footprint_bytes={footprint}",
        flush=True,
    )
    return compressed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--work",
        required=True,
        help="scratch dir (on Micron); HOME for the server goes under it",
    )
    ap.add_argument(
        "--model", default=str(host.MODELS_PRIMARY / "Qwen2.5-3B-Instruct-4bit")
    )
    a = ap.parse_args()
    home = os.path.join(a.work, "home")
    os.makedirs(home, exist_ok=True)
    with arp.heartbeat("mem-1-compressed-probe"):
        tok = prompt_len.load_tokenizer(a.model)
        prompt = arp.make_prompt(tok, CTX_TOKENS)
        p = arp.serve(a.model, PORT, home, os.path.join(a.work, "serve.log"))
        try:
            reading(PORT, "idle")
            r = arp.post(PORT, prompt)
            prompt_len.check_served_length(CTX_TOKENS, r["usage"])
            print(
                f"chat prompt_tokens={r['usage']['prompt_tokens']} wall={r['_wall']:.2f}s",
                flush=True,
            )
            reading(PORT, "after-chat")
            time.sleep(IDLE_SECONDS)
            reading(PORT, f"after-{IDLE_SECONDS}s-idle")
        finally:
            os.killpg(p.pid, signal.SIGTERM)
            try:
                p.wait(60)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
    print(
        "OK: process.compressed_bytes present as an integer in all three readings",
        flush=True,
    )


if __name__ == "__main__":
    try:
        main()
    except ProbeError as e:
        raise SystemExit(f"FAIL: {e}")
