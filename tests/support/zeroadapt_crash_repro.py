"""Exit statuses of one prefill per fresh process on a census tiny (CPU device): ``python -m tests.support.zeroadapt_crash_repro [TYPE] [--runs N]``.

Written for B-107 (gemma4_text died with SIGBUS about one run in two: the tiny's per-layer table was narrower than the tokenizer).

Builds the census tiny once, then runs one prefill per mode in a fresh process, N times each, and prints the exit status of every run (a negative
number is the fatal signal: -10 SIGBUS, -11 SIGSEGV). Modes:
  lm      mlx-lm alone: load + generate 1 token
  vlm     mlx-vlm alone: load + stream_generate 1 token (the reference the census uses)
  engine  the served engine: one chat request through the real gateway (the census' own path)
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

PROMPT = "The quick brown fox jumps over the lazy dog. " * 6


def child(mode: str, directory: str) -> int:
    import faulthandler

    faulthandler.enable()
    import mlx.core as mx

    if "ZEROADAPT_REPRO_GPU" not in __import__("os").environ:
        mx.set_default_device(mx.cpu)
    if mode == "lm":
        from mlx_lm import generate, load

        model, tok = load(directory)
        generate(model, tok, PROMPT, max_tokens=1)
    elif mode == "vlm":
        from mlx_vlm import load, stream_generate

        from tests.support.zeroadapt_reference import _device_info_for_cpu

        _device_info_for_cpu(mx)
        model, processor = load(directory)
        for _ in stream_generate(
            model, processor, PROMPT, max_tokens=1, temperature=0.0
        ):
            pass
    else:
        from tests.support.cpu_serve import serve

        with serve(Path(directory)) as (client, _engine):
            r = client.post(
                "/v1/chat/completions",
                json={
                    "model": "x",
                    "messages": [{"role": "user", "content": PROMPT}],
                    "max_tokens": 1,
                },
            )
            assert r.status_code == 200, r.text[:200]
    print("OK", flush=True)
    return 0


def main() -> int:
    args = sys.argv[1:]
    if args[:1] == ["--child"]:
        return child(args[1], args[2])
    runs = 5
    if "--runs" in args:
        i = args.index("--runs")
        runs = int(args[i + 1])
        del args[i : i + 2]
    modes = ("lm", "vlm", "engine")
    if "--modes" in args:
        i = args.index("--modes")
        modes = tuple(args[i + 1].split(","))
        del args[i : i + 2]
    # an existing checkpoint (real weights); with --gpu the children keep the default device
    if "--dir" in args:
        i = args.index("--dir")
        out = Path(args[i + 1])
        t = out.name
        del args[i : i + 2]
        if "--gpu" in args:
            args.remove("--gpu")
            import os

            os.environ["ZEROADAPT_REPRO_GPU"] = "1"
    else:
        t = args[0] if args else "gemma4_text"
        import mlx.core as mx

        from tests.support import zeroadapt_census as census

        mx.set_default_device(mx.cpu)
        out = Path(tempfile.mkdtemp(prefix="zeroadapt-crash-")) / t
        assert census.build(t, out) is None
    for mode in modes:
        codes = []
        for _ in range(runs):
            run = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "tests.support.zeroadapt_crash_repro",
                    "--child",
                    mode,
                    str(out),
                ],
                capture_output=True,
                text=True,
                timeout=600,
            )
            codes.append(run.returncode)
            if run.returncode != 0 and "Fatal" in run.stderr:
                frames = [
                    ln.strip()
                    for ln in run.stderr.splitlines()
                    if ln.strip().startswith("File")
                ][:3]
                print(f"  {mode} crash frames: {frames}")
        print(f"{t} {mode}: exit statuses {codes}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
