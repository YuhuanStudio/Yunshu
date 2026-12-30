#!/usr/bin/env python3
"""Lone-row greedy decode tok/s of a served model on a repo tree (round driver generic layer A/B).

argv: --repo --model --label --out [--tokens N --reps R]. Starts a server on 18990-18999 (killed on
exit), one warmup, then R sequential /v1/chat/completions of N max tokens at temperature 0; records
text, completion tokens and decode tok/s. Exits nonzero when a request fails or yields too few tokens.
"""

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
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from yunshu_verify import paths as host  # noqa: E402  (machine paths: one source)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prompt_len  # noqa: E402

PY = host.PYTHON
FILLER = "The harbour town kept a ledger of tides, boats, weather and the names of every ship that passed. "
PROMPT = "Write a long, detailed story about a lighthouse keeper and the sea. Keep going without stopping."


def summarize(runs: list[dict]) -> dict:
    rates = [r["ct"] / r["s"] for r in runs]
    return {
        "tok_s_med": statistics.median(rates),
        "tok_s_all": rates,
        "texts_equal": len({r["text"] for r in runs}) == 1,
    }


def free_port() -> int:
    for port in range(18990, 18999):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise SystemExit("no free port in 18990-18999")


def main() -> int:
    import httpx

    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", type=int, default=512)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument(
        "--ctx-tokens",
        type=int,
        default=None,
        help="served prompt tokens of each first turn (template included); the filler is built to that length",
    )
    ap.add_argument(
        "--filler",
        type=int,
        default=0,
        help="DEPRECATED: repeat a filler paragraph N times before the question; converted to the served "
        "--ctx-tokens of that prompt with the tokenizer (logged)",
    )
    ap.add_argument("--two-turn", action="store_true")
    a = ap.parse_args()
    if a.ctx_tokens is not None and a.filler:
        ap.error("--filler is a deprecated alias of --ctx-tokens; give one")
    ctx = a.ctx_tokens
    tok = prompt_len.load_tokenizer(a.model) if (ctx is not None or a.filler) else None
    if a.filler:
        ctx = prompt_len.served_tokens(tok, FILLER * a.filler + PROMPT)
        print(
            f"warning: --filler {a.filler} is deprecated; using --ctx-tokens {ctx}",
            flush=True,
        )

    def content(suffix: str) -> str:
        """User message for a first turn: the filler built to exactly ctx served tokens, or the bare suffix."""
        if ctx is None:
            return suffix
        return prompt_len.build_text(tok, FILLER, ctx, suffix=suffix)

    repo, out = Path(a.repo).resolve(), Path(a.out).resolve()
    work = out.parent / a.label
    (work / "home").mkdir(parents=True, exist_ok=True)
    port = free_port()
    env = dict(
        _hermetic.scrub()[0],
        PYTHONPATH=f"{repo}/python",
        YUNSHU_MODEL=a.model,
        YUNSHU_AUTH_DISABLED="true",
        HOME=str(work / "home"),
        HF_HUB_OFFLINE="1",
        PYTHONUNBUFFERED="1",
        YUNSHU_CONSOLE="0",
    )
    with open(work / "server.log", "w") as log:
        proc = subprocess.Popen(
            [
                PY,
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

            def one() -> dict:
                s = time.perf_counter()
                r = httpx.post(
                    base + "/v1/chat/completions",
                    timeout=600,
                    json={
                        "model": os.path.basename(a.model),
                        "temperature": 0,
                        "max_tokens": a.tokens,
                        "messages": [{"role": "user", "content": content(PROMPT)}],
                    },
                )
                dt = time.perf_counter() - s
                r.raise_for_status()
                b = r.json()
                if ctx is not None:
                    prompt_len.check_served_length(ctx, b["usage"])
                return {
                    "text": b["choices"][0]["message"]["content"],
                    "ct": b["usage"]["completion_tokens"],
                    "pt": b["usage"]["prompt_tokens"],
                    "s": dt,
                }

            one()
            runs = [one() for _ in range(a.reps)]
            if any(r["ct"] < a.tokens // 2 for r in runs):
                raise SystemExit(f"too few tokens: {[r['ct'] for r in runs]}")
            two = None
            if a.two_turn:
                q1 = content("In two sentences, what is the text above about?")
                msgs = [{"role": "user", "content": q1}]

                def chat(m):
                    r = httpx.post(
                        base + "/v1/chat/completions",
                        timeout=600,
                        json={
                            "model": os.path.basename(a.model),
                            "temperature": 0,
                            "max_tokens": 300,
                            "messages": m,
                        },
                    )
                    r.raise_for_status()
                    return r.json()

                t1 = chat(msgs)
                if ctx is not None:
                    prompt_len.check_served_length(ctx, t1["usage"])
                msgs += [
                    t1["choices"][0]["message"],
                    {"role": "user", "content": "Now say it in five words."},
                ]
                t2 = chat(msgs)
                det = t2["usage"].get("prompt_tokens_details") or {}
                two = {
                    "t1_finish": t1["choices"][0]["finish_reason"],
                    "t1_prompt_tokens": t1["usage"]["prompt_tokens"],
                    "t1_completion_tokens": t1["usage"]["completion_tokens"],
                    "t2_prompt_tokens": t2["usage"]["prompt_tokens"],
                    "t2_cached_tokens": det.get("cached_tokens"),
                    "t1_text": t1["choices"][0]["message"]["content"],
                    "t2_text": t2["choices"][0]["message"]["content"],
                }
            res = {
                "two_turn": two,
                "prompt_tokens": runs[0]["pt"],
                "label": a.label,
                "repo": str(repo),
                "tokens": runs[0]["ct"],
                **summarize(runs),
                "text0": runs[0]["text"],
            }
            out.write_text(json.dumps(res, ensure_ascii=False, indent=2))
            print(
                json.dumps({k: v for k, v in res.items() if k != "text0"}), flush=True
            )
        finally:
            proc.kill()
            proc.wait()
    return 0


if __name__ == "__main__":
    sys.exit(main())
