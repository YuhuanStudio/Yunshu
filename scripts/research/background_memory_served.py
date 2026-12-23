"""Background work gives its memory to a conversation, on a real server (run under gpuq).

    background_memory_served.py --model DIR --work DIR --out F.json [--background 6] [--chats 4]

The server gets a memory ceiling that holds its weights and about two and a half of the probe's requests, so the
background requests fill it. Then, under that ceiling:
- ``chats`` interactive prompts of the same size, one after another, beside ``background`` whole background replies and
  one streamed one: each chat completes, at least one background row gives its memory up, and every whole background
  reply arrives complete, as one reply. The streamed one completes or ends with the retryable error.
- a main and three subagent requests (Claude Code's header) at once: all four complete.
The text of each background reply is compared with the same prompt served alone; differences are counted, not judged
(rows that share a batch may differ in the last bits).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

GIB = 1 << 30
MAX_TOKENS = 384
RESERVE_GB = 0.5
BACKGROUND = {"X-Yunshu-Class": "background"}
SEEN = re.compile(r"estimated ([\d.]+) GiB, free under the working set ([\d.]+) GiB")
GAVE = (
    "background_row_requeued_for_memory",
    "background_row_ended_for_memory",
    "background_reply_restarted",
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=18996)
    ap.add_argument("--background", type=int, default=6)
    ap.add_argument("--chats", type=int, default=4)
    ap.add_argument("--sentences", type=int, default=1200)
    ap.add_argument("--rows", type=float, default=2.5)
    a = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import apc_restart_probe as probe
    import request_class_served as served
    from qwen4_spec67_paths import counters, document, stop

    os.makedirs(a.work, exist_ok=True)
    os.environ.update(
        YUNSHU_AUTH_DISABLED="1",
        YUNSHU_CONSOLE="0",
        YUNSHU_FILES_DIR=os.path.join(a.work, "files"),
        YUNSHU_MEMORY_RESERVE_GB=str(RESERVE_GB),
    )
    served.MAX_TOKENS = MAX_TOKENS

    def prompt(name: str, seed: int) -> list:
        text = document(f"{name}.", seed, a.sentences)
        return [{"role": "user", "content": text + " Continue it, 300 words."}]

    def whole(name: str, seed: int, headers=None) -> dict:
        t0 = time.perf_counter()
        body = {
            "model": "m",
            "messages": prompt(name, seed),
            "max_tokens": MAX_TOKENS,
            "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        r = served.call(a.port, "POST", "/v1/chat/completions", body, headers)
        choice = r["choices"][0]
        return {
            "text": choice["message"]["content"],
            "finish": choice["finish_reason"],
            "tokens": r["usage"]["completion_tokens"],
            "wall_s": round(time.perf_counter() - t0, 2),
        }

    result: dict = {"failures": []}
    fail = result["failures"].append

    def server(tag: str, ceiling: float | None):
        log = os.path.join(a.work, f"{tag}.log")
        if ceiling is None:
            os.environ.pop("YUNSHU_MAX_MEMORY_GB", None)
        else:
            os.environ["YUNSHU_MAX_MEMORY_GB"] = f"{ceiling:.2f}"
        return probe.serve(a.model, a.port, os.path.join(a.work, tag), log), log

    with probe.heartbeat("background memory"):
        # each background prompt alone, and what one such request is estimated at
        p, log = server("alone", 40.0)
        try:
            alone = {i: whole(f"Batch {i}", 100 + i) for i in range(a.background)}
        finally:
            stop(p, 60)
        est, free = map(float, SEEN.findall(Path(log).read_text())[0])
        ceiling = 40.0 - free + RESERVE_GB + a.rows * est * 1.1
        result |= {"estimate_gib": est, "ceiling_gib": round(ceiling, 2)}
        print(json.dumps(result), flush=True)

        p, log = server("beside", ceiling)
        try:
            with cf.ThreadPoolExecutor(a.background + 8) as pool:
                jobs = {
                    i: pool.submit(whole, f"Batch {i}", 100 + i, BACKGROUND)
                    for i in range(a.background)
                }
                streamed = pool.submit(
                    served.stream, a.port, prompt("Streamed", 50), BACKGROUND
                )
                chats = []
                for i in range(a.chats):
                    time.sleep(2.5)  # background rows run again
                    chats.append(served.stream(a.port, prompt(f"Chat {i}", 500 + i)))
                    chats[-1]["background_done"] = sum(j.done() for j in jobs.values())
                    chats[-1]["gave"] = sum(
                        counters(a.port).get(k, 0) for k in GAVE[:2]
                    )
                rows = {i: j.result(1200) for i, j in jobs.items()}
                try:
                    result["streamed"] = streamed.result(1200)
                except RuntimeError as exc:
                    result["streamed"] = {"error": str(exc)[:300]}
                    if "interactive request needed its memory" not in str(exc):
                        fail(f"the streamed background reply: {exc}")
            after = counters(a.port)
            result["counters"] = {k: after.get(k, 0) for k in GAVE}
            # Claude Code's shape: the main request and its subagents at once, more than the ceiling holds together
            barrier = threading.Barrier(4)

            def agent(name: str, seed: int, kind: str) -> dict:
                barrier.wait()
                head = {"x-claude-code-request-class": kind}
                return served.stream(a.port, prompt(name, seed), head)

            with cf.ThreadPoolExecutor(4) as pool:
                asked = [
                    pool.submit(agent, f"Sub {i}", 900 + i, "subagent")
                    for i in range(3)
                ] + [pool.submit(agent, "Main", 950, "main")]
                result["agents"] = [x.result(600) for x in asked]
            again = counters(a.port)
            if any(again.get(k, 0) != after.get(k, 0) for k in GAVE):
                fail("a subagent row was stopped for memory")
            if any(x["class"] != "interactive" for x in result["agents"]):
                fail("a subagent request is not interactive")
        finally:
            stop(p, 60)
        text = Path(log).read_text()
        for bad in ("Traceback", "OutOfMemory"):
            if bad in text:
                fail(f"{bad} in the server log")

    if not any(result["counters"][k] for k in GAVE[:2]):
        fail("no background row gave memory up: the ceiling was not reached")
    for i, r in rows.items():
        if not r["text"] or r["finish"] not in ("stop", "length"):
            fail(f"background reply {i} is not complete")
    result["same_text_as_alone"] = sum(
        r["text"] == alone[i]["text"] for i, r in rows.items()
    )
    result["chats"] = chats
    result["background"] = {
        i: {k: v for k, v in r.items() if k != "text"} for i, r in rows.items()
    }
    result["complete"] = not result["failures"]
    Path(a.out).write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1), flush=True)
    return 0 if result["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
