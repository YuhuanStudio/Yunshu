"""Drive the SPEC-67 paths on a real server and compare every reply with a cold one (R2-MEMORY; run under gpuq).

    qwen4_spec67_paths.py --model DIR --work DIR --out F.json [--ctx 65536]

Server lifetimes: cold (prefix cache off) records 256 greedy tokens with logprobs for every prompt; warm (RAM + SSD) serves
two requests with one prefix while its write is in flight, adopts a second turn while the first turn's write is pending, and
cancels a turn then asks it again; restart (same SSD, empty RAM) asks again from the files; corrupt (every saved array without
the token axis, i.e. the recurrent states, scaled) must FAIL the same comparison on a real restore, which proves the
comparison can see a wrong state. Exit 1 when a path did not engage, a reply differs, or the corruption goes unnoticed.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import contextlib
import http.client
import json
import os
import shutil
import signal
import sys
import time
import urllib.request
from pathlib import Path

PATHS = (
    "apc_lookup_served_inflight",
    "apc_lookup_adopted",
    "apc_adopted_while_write_pending",
    "apc_reference_capture",
)
MAX_TOKENS = 256
LOGPROB_TOL = 0.1  # a restored prefix is not bit-identical to a cold prefill on this model; a wrong state moves far more
TIE_MARGIN = 0.1  # the cold run's top two this close: either token is the same model


def compare(cold: list, got: list) -> str | None:
    """None when two greedy replies agree: the same tokens with the same logprobs, up to the first place where the cold
    run itself was a near tie. Each element is ``(token, logprob, runner-up margin)``."""
    if not cold:
        return "no cold reply"
    for i, (c, g) in enumerate(zip(cold, got, strict=False)):
        if c[0] != g[0]:
            if c[2] < TIE_MARGIN:
                return None
            return f"token {i}: cold {c[0]!r} got {g[0]!r} (cold margin {c[2]:.2f})"
        if abs(c[1] - g[1]) > LOGPROB_TOL:
            return f"token {i} {c[0]!r}: logprob {c[1]:.3f} got {g[1]:.3f}"
    if len(cold) != len(got):
        return f"length {len(cold)} got {len(got)}"
    return None


def request(port: int, messages: list, cancel_after: float = 0.0) -> dict:
    body = json.dumps(
        {
            "model": "m",
            "messages": messages,
            "max_tokens": MAX_TOKENS,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "logprobs": True,
            "top_logprobs": 2,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    )
    t0 = time.perf_counter()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=900)
    conn.request(
        "POST", "/v1/chat/completions", body, {"Content-Type": "application/json"}
    )
    resp = conn.getresponse()
    if resp.status != 200:
        raise RuntimeError(f"status {resp.status}: {resp.read()[:300]!r}")
    text, usage, finished, tokens = "", None, False, []
    for raw in resp:
        line = raw.decode().strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            finished = True
            break
        ev = json.loads(data)
        if "error" in ev:
            raise RuntimeError(f"stream error: {ev['error']}")
        choice = (ev.get("choices") or [{}])[0]
        delta = choice.get("delta") or {}
        text += delta.get("content") or ""
        for e in (choice.get("logprobs") or {}).get("content") or []:
            top = e.get("top_logprobs") or []
            margin = top[0]["logprob"] - top[1]["logprob"] if len(top) > 1 else 99.0
            tokens.append((e["token"], e["logprob"], margin))
        usage = ev.get("usage") or usage
        if cancel_after and text:
            conn.close()
            return {"cancelled": True, "text": text}
    conn.close()
    if not (finished and usage):
        raise RuntimeError("incomplete stream")
    return {
        "text": text,
        "tokens": tokens,
        "wall": round(time.perf_counter() - t0, 2),
        "prompt_tokens": usage["prompt_tokens"],
        "cached": int(
            (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        ),
    }


def counters(port: int) -> dict:
    status = json.load(
        urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/yunshu/status", timeout=30)
    )
    opt = status.get("optimizations") or {}
    return {k: (opt.get(k) or {}).get("count", 0) for k in opt}


def corrupt(root: str) -> int:
    """Scale every floating array of the saved checkpoints that has no token axis (recurrent states, block summaries)."""
    import mlx.core as mx

    changed = 0
    for path in Path(root).rglob("exact_*.safetensors"):
        arrays, meta = mx.load(str(path), return_metadata=True)
        n = len(meta.get("token_ids", "").split(","))
        out = {}
        for name, a in arrays.items():
            if mx.issubdtype(a.dtype, mx.floating) and a.size and n not in a.shape:
                out[name] = a * 0.25
                changed += 1
            else:
                out[name] = a
        mx.save_safetensors(str(path), out, metadata=meta)
    return changed


def stop(p, grace: float) -> None:
    """SIGINT so the server writes what it holds, SIGKILL after ``grace``."""
    os.killpg(p.pid, signal.SIGINT)
    with contextlib.suppress(Exception):
        p.wait(grace)
    if p.poll() is None:
        os.killpg(p.pid, signal.SIGKILL)
        p.wait(30)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--port", type=int, default=18996)
    ap.add_argument("--ctx", type=int, default=65536)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import apc_restart_probe as probe
    import prompt_len

    os.environ.update(
        YUNSHU_DEBUG_ROUTES="1",
        YUNSHU_AUTH_DISABLED="1",
        YUNSHU_CONSOLE="0",
        YUNSHU_APC_REFERENCE_MIN_GB="0.05",
    )
    tok = prompt_len.load_tokenizer(a.model)

    def doc(marker: str, n: int) -> str:
        body = probe.make_prompt(tok, n)
        half = len(body) // 2
        return f"{marker} {body[:half]} The secret code is zebra-4711. {body[half:]}"

    big = doc("conversation alpha", a.ctx)
    other = doc("conversation omega", a.ctx)
    ask = " Give the secret code, then count from 1 to 90."

    def user(text):
        return [{"role": "user", "content": text}]

    def follow(base: list, reply: str, question: str):
        return [*base, {"role": "assistant", "content": reply}, *user(question)]

    first = user(big + ask)
    sib_b = user(big + " Name the secret code, then list the squares of 1 to 60.")
    sib_c = user(big + " Spell the secret code backwards, then count down from 90.")
    other_first = user(other + ask)
    again = "Repeat the code twice, then count to 80."
    digits = "What digits does the code end with? Then count to 70."
    home = os.path.join(a.work, "home")
    os.makedirs(home, exist_ok=True)
    result: dict = {
        "ctx": a.ctx,
        "cold": {},
        "warm": {},
        "restart": {},
        "corrupt": {},
        "failures": [],
    }

    def serve(env: dict, log: str):
        os.environ.update(env)
        return probe.serve(a.model, a.port, home, os.path.join(a.work, log))

    p = serve({"YUNSHU_APC_MEMORY_GB": "0", "YUNSHU_APC_DISK": "0"}, "cold.log")
    try:
        with probe.heartbeat("spec67 cold"):
            cold = result["cold"]
            cold["first"] = request(a.port, first)
            cold["sib_b"] = request(a.port, sib_b)
            cold["sib_c"] = request(a.port, sib_c)
            cold["other"] = request(a.port, other_first)
            second = follow(other_first, cold["other"]["text"], again)
            cold["second"] = request(a.port, second)
            third = follow(second, cold["second"]["text"], digits)
            cold["third"] = request(a.port, third)
    finally:
        stop(p, 30)

    warm_env = {
        "YUNSHU_APC_MEMORY_GB": "16",
        "YUNSHU_APC_DISK": "1",
        "YUNSHU_APC_DISK_CHUNKS": "0",
    }
    p = serve(warm_env, "warm.log")
    try:
        with probe.heartbeat("spec67 warm"), cf.ThreadPoolExecutor(3) as ex:
            warm = result["warm"]
            warm["first"] = request(a.port, first)
            # two requests with one prefix while the first turn's write is in flight
            fb, fc = (
                ex.submit(request, a.port, sib_b),
                ex.submit(request, a.port, sib_c),
            )
            warm["sib_b"], warm["sib_c"] = fb.result(), fc.result()
            # the second turn at once: its tip's write is still pending when it is adopted
            warm["other"] = request(a.port, other_first)
            warm["second"] = request(a.port, second)
            warm["cancelled"] = request(a.port, third, cancel_after=1.0)
            time.sleep(2)
            warm["third"] = request(a.port, third)
            result["counters_warm"] = counters(a.port)
    finally:
        stop(p, 180)

    def from_files(phase: str) -> None:
        r = result[phase]
        p = serve(warm_env, f"{phase}.log")
        try:
            with probe.heartbeat(f"spec67 {phase}"):
                r["first"] = request(a.port, first)
                r["second"] = request(a.port, second)
                r["third"] = request(a.port, third)
                r["sib_b"] = request(a.port, sib_b)
        finally:
            stop(p, 120)

    saved = os.path.join(a.work, "ssd-copy")
    shutil.copytree(home, saved)
    from_files("restart")
    shutil.rmtree(home)
    shutil.copytree(saved, home)
    result["corrupted_files"] = corrupt(home)
    from_files("corrupt")

    for phase in ("warm", "restart"):
        for name, got in result[phase].items():
            if name in cold and not got.get("cancelled"):
                why = compare(cold[name]["tokens"], got["tokens"])
                if why:
                    result["failures"].append(f"{phase}.{name}: {why}")
    seen = {
        name: compare(cold[name]["tokens"], got["tokens"])
        for name, got in result["corrupt"].items()
        if got.get("cached")
    }
    result["corrupt_seen"] = seen
    if not result["corrupted_files"]:
        result["failures"].append("corruption: no array was changed")
    if not any(seen.values()):
        result["failures"].append(
            f"corruption went unnoticed (restored replies: {sorted(seen)})"
        )
    missing = [k for k in PATHS if not result["counters_warm"].get(k)]
    if missing:
        result["failures"].append(f"paths not engaged: {missing}")
    if not result["restart"]["first"]["cached"]:
        result["failures"].append("restart.first restored nothing from the SSD")
    print(
        json.dumps(
            {
                "failures": result["failures"],
                "counters": {k: result["counters_warm"].get(k, 0) for k in PATHS},
                "cached": {
                    f"{ph}.{n}": v.get("cached")
                    for ph in ("warm", "restart", "corrupt")
                    for n, v in result[ph].items()
                },
                "corrupt_seen": {k: bool(v) for k, v in seen.items()},
                "corrupted_files": result["corrupted_files"],
            }
        ),
        flush=True,
    )
    if a.out:
        Path(a.out).write_text(json.dumps(result, indent=1))
    return 1 if result["failures"] else 0


if __name__ == "__main__":
    sys.exit(main())
