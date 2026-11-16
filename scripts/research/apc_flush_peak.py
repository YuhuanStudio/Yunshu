"""One long prompt on a fresh server, then the process-wide Metal peak and the APC flush line: the memory cost of a
request's end-of-prefill checkpoints (``apc_manager`` flush). Run under gpuq; compare two checkouts via PYTHONPATH."""

import argparse
import json
import os
import re
import signal
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import apc_restart_probe as probe  # noqa: E402
import prompt_len  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--port", type=int, default=18991)
    ap.add_argument("--ctx-tokens", type=int, default=131072)
    a = ap.parse_args()
    tok = prompt_len.load_tokenizer(a.model)
    prompt = probe.make_prompt(tok, a.ctx_tokens)
    home = os.path.join(a.work, "home")
    os.makedirs(home, exist_ok=True)
    log = os.path.join(a.work, "s.log")
    p = probe.serve(a.model, a.port, home, log)
    try:
        r = probe.post(a.port, prompt, timeout=3000)
        prompt_len.check_served_length(a.ctx_tokens, r["usage"])
        mem = json.load(
            urllib.request.urlopen(
                f"http://127.0.0.1:{a.port}/v1/yunshu/memory", timeout=30
            )
        )
        peak = (mem.get("mlx") or {}).get("peak_bytes") or 0
        text = Path(log).read_text(errors="replace")
        flush = re.findall(r"APC flush: .*", text)
        print("wall", round(r["_wall"], 1), "usage", r["usage"], flush=True)
        print("metal_peak_gib", round(peak / 2**30, 2), flush=True)
        print("flush", flush[-1] if flush else "none", flush=True)
    finally:
        os.killpg(p.pid, signal.SIGKILL)


if __name__ == "__main__":
    main()
