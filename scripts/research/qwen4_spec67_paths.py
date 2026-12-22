"""Drive the SPEC-67 paths on a real server and compare every reply with a cold one (R2-MEMORY; run under gpuq).

    qwen4_spec67_paths.py --model DIR --work DIR --out F.json [--ctx 65536]

Three server lifetimes: cold (prefix cache off) records the reference reply of every prompt; warm (RAM + SSD) sends a long
turn, then two requests with its prefix at once while its write is in flight, then its second turn (adoption) with another
write queued, then a cancelled third turn and that turn again; restart (same SSD, empty RAM) asks everything again from the
files. Replies are greedy and ask for a code planted in the prompt, so a wrong restored state shows as a different reply.
Exit 1 when a path did not engage, a request failed or a reply differs from its cold one.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import contextlib
import http.client
import json
import os
import signal
import sys
import time
import urllib.request
from pathlib import Path

PATHS = ("apc_lookup_served_inflight", "apc_lookup_adopted", "apc_reference_capture")
MAX_TOKENS = 48


def same_reply(cold: str, got: str, chars: int = 24) -> bool:
    """The replies agree: the planted code and the opening text (greedy ties may drift later on a restored row)."""
    return bool(cold) and cold.strip()[:chars] == got.strip()[:chars]


def request(port: int, messages: list, cancel_after: float = 0.0) -> dict:
    body = json.dumps(
        {
            "model": "m",
            "messages": messages,
            "max_tokens": MAX_TOKENS,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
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
    text, usage, finished = "", None, False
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
        delta = (ev.get("choices") or [{}])[0].get("delta") or {}
        text += delta.get("content") or ""
        usage = ev.get("usage") or usage
        if cancel_after and text:
            conn.close()
            return {"cancelled": True, "text": text}
    conn.close()
    if not (finished and usage):
        raise RuntimeError("incomplete stream")
    return {
        "text": text,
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

    def user(text):
        return [{"role": "user", "content": text}]

    first = user(big + " What is the secret code? Reply with the code only.")
    sib_b = user(big + " Name the secret code in one short sentence.")
    sib_c = user(big + " Spell the secret code backwards.")
    home = os.path.join(a.work, "home")
    os.makedirs(home, exist_ok=True)
    result: dict = {"ctx": a.ctx, "cold": {}, "warm": {}, "restart": {}, "failures": []}

    def serve(env: dict, log: str):
        os.environ.update(env)
        return probe.serve(a.model, a.port, home, os.path.join(a.work, log))

    def follow(reply: str, question: str):
        return [*first, {"role": "assistant", "content": reply}, *user(question)]

    p = serve({"YUNSHU_APC_MEMORY_GB": "0", "YUNSHU_APC_DISK": "0"}, "cold.log")
    try:
        with probe.heartbeat("spec67 cold"):
            cold = result["cold"]
            cold["first"] = request(a.port, first)
            cold["sib_b"] = request(a.port, sib_b)
            cold["sib_c"] = request(a.port, sib_c)
            second = follow(cold["first"]["text"], "Repeat the code twice.")
            cold["second"] = request(a.port, second)
            third = [
                *second,
                {"role": "assistant", "content": cold["second"]["text"]},
                *user("What digits does the code end with?"),
            ]
            cold["third"] = request(a.port, third)
    finally:
        stop(p, 30)

    warm_env = {"YUNSHU_APC_MEMORY_GB": "8", "YUNSHU_APC_DISK": "1"}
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
            # another conversation's write queued ahead, then the second turn (adoption while a write is pending)
            warm["other"] = request(
                a.port,
                user(other + " What is the secret code? Reply with the code only."),
            )
            second = follow(cold["first"]["text"], "Repeat the code twice.")
            warm["second"] = request(a.port, second)
            third = [
                *second,
                {"role": "assistant", "content": cold["second"]["text"]},
                *user("What digits does the code end with?"),
            ]
            warm["cancelled"] = request(a.port, third, cancel_after=1.0)
            time.sleep(2)
            warm["third"] = request(a.port, third)
            result["counters_warm"] = counters(a.port)
    finally:
        stop(p, 180)

    p = serve(warm_env, "restart.log")
    try:
        with probe.heartbeat("spec67 restart"):
            r = result["restart"]
            r["first"] = request(a.port, first)
            r["second"] = request(
                a.port, follow(cold["first"]["text"], "Repeat the code twice.")
            )
            r["third"] = request(a.port, third)
            r["sib_b"] = request(a.port, sib_b)
            result["counters_restart"] = counters(a.port)
    finally:
        stop(p, 120)

    for phase in ("warm", "restart"):
        for name, got in result[phase].items():
            if name in cold and not got.get("cancelled"):
                if not same_reply(cold[name]["text"], got["text"]):
                    result["failures"].append(
                        f"{phase}.{name}: cold {cold[name]['text'][:60]!r} got {got['text'][:60]!r}"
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
                    for ph in ("warm", "restart")
                    for n, v in result[ph].items()
                },
            }
        ),
        flush=True,
    )
    if a.out:
        Path(a.out).write_text(json.dumps(result, indent=1))
    return 1 if result["failures"] else 0


if __name__ == "__main__":
    sys.exit(main())
