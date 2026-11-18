"""Grid-only prefill rule: one prompt sent with different cache breakpoints (none / early / mid / late) must give the same
tokens and logprobs on a cold server. Each variant is a fresh server on a fresh home (nothing to restore), so any difference
comes from where the prefill was cut. Run under gpuq on the tiny Flash-Next checkpoint; exits nonzero on a difference.

Usage: python split_breakpoints.py --model <ckpt dir> --work <dir> --port 18990 [--blocks 4 --block-words 380]
"""

import argparse
import json
import os
import signal
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

VARIANTS = {
    "none": None,
    "early": 0,
    "mid": 1,
    "late": 2,
}  # index of the block that carries the breakpoint


def blocks(count: int, words: int) -> list[str]:
    """``count`` text blocks of ``words`` words; the words never repeat across blocks."""
    return [" ".join(f"w{b}x{i}" for i in range(words)) for b in range(count)]


def body(parts: list[str], marker: int | None) -> dict:
    content = [{"type": "text", "text": p} for p in parts]
    if marker is not None:
        content[marker]["prompt_cache_breakpoint"] = {"type": "ephemeral"}
    return {
        "model": "m",
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 32,
        "temperature": 0,
        "logprobs": True,
        "top_logprobs": 2,
    }


def digest(resp: dict) -> dict:
    ch = resp["choices"][0]
    lp = [
        (
            t["token"],
            t["logprob"],
            [(x["token"], x["logprob"]) for x in t.get("top_logprobs", [])],
        )
        for t in (ch.get("logprobs") or {}).get("content", [])
    ]
    return {
        "text": (ch["message"].get("content") or "")
        + (ch["message"].get("reasoning_content") or ""),
        "lp": lp,
        "prompt_tokens": (resp.get("usage") or {}).get("prompt_tokens"),
    }


def compare(results: dict[str, dict]) -> list[str]:
    """Problems of a set of variant digests against the first (the no-breakpoint one); empty means identical."""
    names = list(results)
    base = results[names[0]]
    bad = []
    for name in names[1:]:
        r = results[name]
        if r["prompt_tokens"] != base["prompt_tokens"]:
            bad.append(
                f"{name}: prompt_tokens {r['prompt_tokens']} != {base['prompt_tokens']} (harness: not the same prompt)"
            )
        elif r["text"] != base["text"]:
            bad.append(f"{name}: text differs")
        elif r["lp"] != base["lp"]:
            d = max(
                (abs(a[1] - b[1]) for a, b in zip(r["lp"], base["lp"], strict=False)),
                default=0.0,
            )
            bad.append(
                f"{name}: logprobs differ (max |dlogprob| {d:.6f}, tokens equal)"
            )
    if not base["lp"]:
        bad.append("no logprobs returned")
    return bad


def run(model: str, work: str, port: int, parts: list[str]) -> dict[str, dict]:
    import apc_restart_probe as probe

    results = {}
    for name, marker in VARIANTS.items():
        home = os.path.join(work, f"home-{name}")
        os.makedirs(home, exist_ok=True)
        env_old = {k: os.environ.get(k) for k in ("HOME",)}
        p = probe.serve(model, port, home, os.path.join(work, f"{name}.log"))
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                json.dumps(body(parts, marker)).encode(),
                {"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=900) as r:
                results[name] = digest(json.load(r))
            print(
                f"[{name}] prompt_tokens={results[name]['prompt_tokens']} generated={len(results[name]['lp'])}",
                flush=True,
            )
        finally:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait(60)
            for k, v in env_old.items():
                if v is None:
                    os.environ.pop(k, None)
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--port", type=int, default=18990)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--block-words", type=int, default=380)
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    results = run(a.model, a.work, a.port, blocks(a.blocks, a.block_words))
    bad = compare(results)
    for line in bad:
        print("FAIL", line)
    print("PASS identical across breakpoints" if not bad else "FAIL")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
