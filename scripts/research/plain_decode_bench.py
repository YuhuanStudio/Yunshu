#!/usr/bin/env python3
"""Plain (spec off) decode tok/s of a served model on a repo tree, streamed: the rate after the first token, per rep.

argv: --repo TREE --model DIR --out FILE.json [--tokens 96] [--reps 5] [--ctx-tokens N] [--env K=V ...]
One server on 18990-18999 (SIGKILLed on every exit path), YUNSHU_DRAFT=off, one warmup request, then ``reps`` greedy streamed
requests. Exits nonzero when a request fails or yields fewer than tokens/2 tokens. Run through gpuq with --quiet.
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

import argparse
import json
import os
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from yunshu_verify import paths as host  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

PROMPT = "Write a long, detailed story about a lighthouse keeper and the sea. Keep going without stopping."


def summarize(rates: list[float]) -> dict:
    return {
        "tok_s_med": statistics.median(rates),
        "tok_s_mean": statistics.fmean(rates),
        "tok_s_min": min(rates),
        "tok_s_max": max(rates),
        "tok_s_all": rates,
    }


def rate(first: float, last: float, tokens: int) -> float:
    """Decode rate after the first token: (tokens - 1) intervals over the first-to-last time."""
    if tokens < 2 or last <= first:
        raise RuntimeError(
            f"no decode interval: {tokens} tokens in {last - first:.4f}s"
        )
    return (tokens - 1) / (last - first)


def main() -> int:
    import httpx

    from lone_decode_bench import free_port

    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", type=int, default=96)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--ctx-tokens", type=int, default=None)
    ap.add_argument("--env", action="append", default=[])
    a = ap.parse_args()
    repo, out = Path(a.repo).resolve(), Path(a.out).resolve()
    work = out.with_suffix(".work")
    (work / "home").mkdir(parents=True, exist_ok=True)
    port = free_port()
    env = dict(
        _hermetic.scrub()[0],
        PYTHONPATH=f"{repo}/python",
        YUNSHU_MODEL=a.model,
        YUNSHU_AUTH_DISABLED="true",
        YUNSHU_DRAFT="off",
        YUNSHU_CONSOLE="0",
        YUNSHU_APC_DISK="0",
        HOME=str(work / "home"),
        HF_HUB_OFFLINE="1",
        PYTHONUNBUFFERED="1",
    )
    env.update(dict(kv.split("=", 1) for kv in a.env))
    prompt = PROMPT
    if a.ctx_tokens:
        import prompt_len

        tok = prompt_len.load_tokenizer(a.model)
        prompt = prompt_len.build_text(
            tok,
            "The harbour town kept a ledger of tides, boats and weather. ",
            a.ctx_tokens,
            suffix=PROMPT,
        )
    with open(work / "server.log", "w") as log:
        proc = subprocess.Popen(
            [
                host.PYTHON,
                "-m",
                "uvicorn",
                "--app-dir",
                f"{repo}/python",
                "yunshu_gateway.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
            ],
            cwd=str(repo),
            env=_hermetic.server_env(declared=env),
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            base = f"http://127.0.0.1:{port}"
            t0 = time.time()
            while True:
                if proc.poll() is not None or time.time() - t0 > 900:
                    raise SystemExit("server failed to come up")
                try:
                    if httpx.get(base + "/health", timeout=5).json().get("status") in (
                        "ok",
                        "healthy",
                        "ready",
                    ):
                        break
                except Exception:
                    pass
                time.sleep(1)

            def one() -> float:
                body = {
                    "model": os.path.basename(a.model),
                    "temperature": 0,
                    "max_tokens": a.tokens,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                    "messages": [{"role": "user", "content": prompt}],
                }
                first = last = 0.0
                ntok = 0
                with httpx.stream(
                    "POST", base + "/v1/chat/completions", json=body, timeout=600
                ) as r:
                    r.raise_for_status()
                    for line in r.iter_lines():
                        if not line.startswith("data: ") or line.endswith("[DONE]"):
                            continue
                        d = json.loads(line[6:])
                        if d.get("usage"):
                            ntok = d["usage"]["completion_tokens"]
                        ch = (d.get("choices") or [{}])[0].get("delta", {})
                        if (
                            ch.get("content")
                            or ch.get("reasoning_content")
                            or ch.get("reasoning")
                        ):
                            now = time.perf_counter()
                            first = first or now
                            last = now
                if ntok < a.tokens // 2:
                    raise SystemExit(f"short reply: {ntok} tokens")
                return rate(first, last, ntok)

            one()  # warmup
            rates = [one() for _ in range(a.reps)]
            res = {
                "repo": str(repo),
                "model": a.model,
                "env": a.env,
                "tokens": a.tokens,
                "ctx_tokens": a.ctx_tokens,
                **summarize(rates),
            }
            out.write_text(json.dumps(res, indent=1))
            print(json.dumps(res))
            return 0
        finally:
            proc.send_signal(signal.SIGKILL)
            proc.wait()


if __name__ == "__main__":
    sys.exit(main())
