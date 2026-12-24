"""Memory admission under a heavy mixed load, on a real server (B-228; run under gpuq).

    mixed_memory_served.py --model DIR --work DIR --out F.json [--ceiling-gb G]

1. four 32K prompts and one 128K prompt at once, each a new conversation;
2. the same five again as a follow-up turn, with a short chat in the middle of them;
3. one 262K prompt, then the same prompt twice more.

Every request has to end complete: no refusal, no error event, no Metal out-of-memory, no repeated prompt that starts
from nothing. The report has first token, decode speed, cached tokens and the wait for memory of each request, and the
server's memory (Metal peak, footprint, compressed) and this Mac's swap after each part. With ``--ceiling-gb`` the same
load has to share less memory: requests wait then, and none may be refused.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path

MAX_TOKENS = 200
WORDS_PER_TOKEN = 0.78  # of ``document``; the served count is in the report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=18997)
    ap.add_argument("--ceiling-gb", type=float)
    ap.add_argument("--scale", type=float, default=1.0, help="of the prompt sizes")
    a = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import apc_restart_probe as probe
    from qwen4_spec67_paths import document, stop

    os.makedirs(a.work, exist_ok=True)
    os.environ.update(
        YUNSHU_AUTH_DISABLED="1",
        YUNSHU_CONSOLE="0",
        YUNSHU_FILES_DIR=os.path.join(a.work, "files"),
    )
    if a.ceiling_gb:
        os.environ["YUNSHU_MAX_MEMORY_GB"] = f"{a.ceiling_gb:.1f}"
    base = f"http://127.0.0.1:{a.port}"
    result: dict = {"parts": {}, "failures": [], "ceiling_gb": a.ceiling_gb}
    fail = result["failures"].append
    lock = threading.Lock()

    def text(name: str, seed: int, tokens: int) -> str:
        # ``document`` writes about 20 tokens a sentence
        return document(f"{name}.", seed, max(1, int(tokens * a.scale / 20)))

    def ask(name: str, messages: list) -> dict:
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
        ).encode()
        req = urllib.request.Request(
            base + "/v1/chat/completions",
            body,
            {"Content-Type": "application/json"},
        )
        row: dict = {"name": name}
        t0 = time.perf_counter()
        first = last = None
        out: list[str] = []
        try:
            with urllib.request.urlopen(req, timeout=1800) as r:
                for raw in r:
                    line = raw.decode().strip()
                    if not line.startswith("data:"):
                        continue
                    if line[5:].strip() == "[DONE]":
                        row["done"] = True
                        break
                    ev = json.loads(line[5:])
                    if "error" in ev:
                        raise RuntimeError(f"error event: {ev['error']}")
                    choice = (ev.get("choices") or [{}])[0]
                    if piece := (choice.get("delta") or {}).get("content"):
                        last = time.perf_counter()
                        first = first or last
                        out.append(piece)
                    row["finish"] = choice.get("finish_reason") or row.get("finish")
                    if usage := ev.get("usage"):
                        row["prompt"] = usage["prompt_tokens"]
                        row["tokens"] = usage["completion_tokens"]
                        row["cached"] = (usage.get("prompt_tokens_details") or {}).get(
                            "cached_tokens"
                        ) or 0
                    if stats := ev.get("x_yunshu"):
                        queue = (stats.get("reasons") or {}).get("queue") or {}
                        row["wait_ms"] = queue.get("waited_ms")
        except Exception as exc:  # noqa: BLE001 - the failure is the result
            detail = getattr(exc, "read", lambda: b"")()[:300]
            row["error"] = f"{type(exc).__name__}: {exc} {detail!r}"
        row["wall_s"] = round(time.perf_counter() - t0, 2)
        if first and last:
            row["ttft_s"] = round(first - t0, 2)
            if row.get("tokens", 0) > 1 and last > first:
                row["tok_s"] = round((row["tokens"] - 1) / (last - first), 1)
        row["reply"] = "".join(out)
        if "error" in row or not row.get("done") or not row["reply"]:
            with lock:
                fail(f"{name}: {row.get('error', 'incomplete')}")
        print(json.dumps({k: v for k, v in row.items() if k != "reply"}), flush=True)
        return row

    def memory() -> dict:
        with urllib.request.urlopen(base + "/v1/yunshu/memory", timeout=60) as r:
            m = json.loads(r.read())
        return {
            "metal_peak_gb": m["mlx"].get("peak_gb"),
            "metal_active_gb": m["mlx"].get("active_gb"),
            "footprint_peak_gb": m["process"].get("footprint_peak_gb"),
            "compressed_gb": m["process"].get("compressed_gb"),
            "swap_used_gb": m["host"].get("swap_used_gb"),
        }

    def part(name: str, rows: list[dict], t0: float) -> None:
        result["parts"][name] = {
            "wall_s": round(time.perf_counter() - t0, 1),
            "requests": [{k: v for k, v in r.items() if k != "reply"} for r in rows],
            "memory": memory(),
        }

    user = lambda t: {"role": "user", "content": t}  # noqa: E731
    server = probe.serve(
        a.model,
        a.port,
        os.path.join(a.work, "home"),
        log := os.path.join(a.work, "server.log"),
    )
    try:
        with probe.heartbeat("mixed memory"), cf.ThreadPoolExecutor(8) as pool:
            ask("warm", [user("Say hello.")])
            result["parts"]["start"] = {"memory": memory()}
            sizes = [("32K", 32768)] * 4 + [("128K", 131072)]
            talks = [
                [user(text(f"Case {i}", 10 + i, n) + " Summarise it in 120 words.")]
                for i, (_, n) in enumerate(sizes)
            ]
            t0 = time.perf_counter()
            rows = list(
                pool.map(ask, [f"{s} #{i}" for i, (s, _) in enumerate(sizes)], talks)
            )
            part("five at once", rows, t0)
            for talk, row in zip(talks, rows, strict=True):
                talk += [
                    {"role": "assistant", "content": row["reply"] or "-"},
                    user("Which chapter was the longest? Answer in 60 words."),
                ]
            t0 = time.perf_counter()
            turns = [
                pool.submit(ask, f"{s} #{i} turn 2", talk)
                for i, ((s, _), talk) in enumerate(zip(sizes, talks, strict=True))
            ]
            time.sleep(1)
            short = ask("short chat between", [user("Name three rivers.")])
            rows = [t.result() for t in turns]
            part("second turns", [*rows, short], t0)
            for r in rows:
                if "error" not in r and r.get("cached", 0) < 0.5 * r.get("prompt", 0):
                    fail(f"{r['name']}: only {r.get('cached')} of {r['prompt']} cached")
            long = [user(text("Archive", 99, 262144) + " Summarise it in 120 words.")]
            t0 = time.perf_counter()
            rows = [ask(f"262K run {i}", long) for i in (1, 2, 3)]
            part("262K three times", rows, t0)
            for r in rows[1:]:
                if "error" not in r and r.get("cached", 0) < 0.9 * r.get("prompt", 0):
                    fail(f"{r['name']}: only {r.get('cached')} of {r['prompt']} cached")
    finally:
        stop(server, 120)
    said = Path(log).read_text(errors="replace")
    result["log"] = {
        name: said.count(name)
        for name in (
            "request held in queue",
            "request refused",
            "ending one request",
            "served by compressing idle memory",
            "admitted without its APC checkpoint flush",
            "OutOfMemory",
            "Traceback",
        )
    }
    for bad in ("request refused", "ending one request", "OutOfMemory", "Traceback"):
        if result["log"][bad]:
            fail(f"{result['log'][bad]} x '{bad}' in the server log")
    result["complete"] = not result["failures"]
    Path(a.out).write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "parts"}, indent=1))
    return 0 if result["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
