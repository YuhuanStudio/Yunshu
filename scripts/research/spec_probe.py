"""Speculation probe: acceptance and decode speed of one served model on a few greedy prompts (MODM, DFlash vs MTP root cause).

  python spec_probe.py MODEL_DIR PORT OUT_DIR   (writes OUT_DIR/probe-<YUNSHU_DRAFT or default>.json)

Runs the real server in this process (main thread), a client thread posts three greedy prompts twice (the first round warms) and
writes OUT_JSON with, per request: the ``x_yunshu.speculative`` object (mode, drafted, accepted, acceptance_rate, rounds, per_depth),
completion tokens and the server-reported decode tok/s. Run through gpuq once per configuration (set YUNSHU_DRAFT=mtp for the head).
"""

from __future__ import annotations

import sys as _hermetic_sys
from pathlib import Path as _HermeticPath

# Load this tool without changing the engine tree selected by PYTHONPATH.
_hermetic_sys.path.insert(
    0, str(_HermeticPath(__file__).resolve().parents[2] / "python")
)
from yunshu_verify import hermetic as _hermetic  # noqa: E402

_hermetic_sys.path.pop(0)

import json
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path

PROMPTS = {
    "prose": "Explain in detail why the sky is blue and why sunsets are red.",
    "code": "Write a Python function that returns the n-th Fibonacci number, with a docstring and three unit tests.",
    "zh": "請用繁體中文詳細說明量子電腦與一般電腦的差別，並舉三個生活中的例子。",
}


def post(base: str, body: dict) -> dict:
    req = urllib.request.Request(
        base + "/v1/chat/completions",
        json.dumps(body).encode(),
        {"content-type": "application/json"},
    )
    return json.loads(urllib.request.urlopen(req, timeout=900).read().decode())


def client(port: int, out: Path) -> None:
    base = f"http://127.0.0.1:{port}"
    rows = []
    try:
        for _ in range(600):
            try:
                if (
                    urllib.request.urlopen(base + "/health/ready", timeout=3).status
                    == 200
                ):
                    break
            except Exception:
                time.sleep(2)
        for rep in range(2):
            for name, text in PROMPTS.items():
                t0 = time.perf_counter()
                j = post(
                    base,
                    {
                        "model": "m",
                        "messages": [{"role": "user", "content": text}],
                        "max_tokens": 256,
                        "temperature": 0,
                    },
                )
                wall = time.perf_counter() - t0
                x = j.get("x_yunshu") or {}
                rows.append(
                    {
                        "rep": rep,
                        "prompt": name,
                        "completion_tokens": (j.get("usage") or {}).get(
                            "completion_tokens"
                        ),
                        "wall_s": round(wall, 3),
                        "speculative": x.get("speculative"),
                        "decode_tps": (x.get("timing") or {}).get("decode_tps")
                        if isinstance(x.get("timing"), dict)
                        else x.get("decode_tps"),
                        "x_keys": sorted(x),
                    }
                )
    finally:
        out.mkdir(parents=True, exist_ok=True)
        (
            out
            / f"probe-{os.path.basename(os.environ.get('YUNSHU_DRAFT') or 'default')}{'-d' + os.environ['PROBE_CHAIN_DEPTH'] if os.environ.get('PROBE_CHAIN_DEPTH') else ''}.json"
        ).write_text(
            json.dumps(
                {"draft_env": os.environ.get("YUNSHU_DRAFT"), "rows": rows}, indent=1
            )
        )
        print("spec_probe written", flush=True)
        os._exit(0)


def main() -> None:
    _hermetic.scrub(in_place=True)
    model, port, out = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
    if os.environ.get(
        "PROBE_CHAIN_DEPTH"
    ):  # experiment: cap the Flash-Next DFlash chain depth
        from yunshu_engine.arch.qwen4 import flashnext_dflash

        flashnext_dflash.CHAIN_DEPTH = int(os.environ["PROBE_CHAIN_DEPTH"])
    threading.Thread(target=client, args=(port, out), daemon=True).start()
    sys.argv = ["yunshu_cli", "serve", "--model", model, "--port", str(port)]
    if os.environ.get(
        "PROBE_MODELS_DIR"
    ):  # where the drafter is looked for (a --models-dir, as the verify harness starts the server)
        sys.argv += ["--models-dir", os.environ["PROBE_MODELS_DIR"]]
    from yunshu_cli import main as cli_main

    cli_main()


if __name__ == "__main__":
    main()
