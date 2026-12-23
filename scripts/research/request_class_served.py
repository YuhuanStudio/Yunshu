"""Interactive chat beside a running batch, on a real server (run under gpuq).

    request_class_served.py --model DIR --work DIR --out F.json [--reps 8] [--lines 200] [--rate-lines 24]

- chat: ``reps`` interleaved pairs of one interactive reply (about 2K prompt tokens, 256 tokens, greedy), alone and
  beside a batch of ``lines`` lines that share a system prompt. Time to first token, decode tok/s and the largest gap.
  The batch is created before each "beside" reply and cancelled after it, so "alone" has an idle GPU.
- rate: background replies per hour on an idle server, with the prefix cache and without storing anything in it.

On a build before request classes the same script measures the batch as an equal of the chat (the baseline).
Exit 1 when a reply is incomplete, the batch did not run between the replies, or (with classes) a batch line ran beside
the chat.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import statistics
import sys
import time
import urllib.request
from pathlib import Path

MAX_TOKENS = 256


def median(xs: list[float]) -> float | None:
    return round(statistics.median(xs), 2) if xs else None


def summary(rows: list[dict]) -> dict:
    out: dict = {"n": len(rows)}
    for key in ("ttft_ms", "decode_tps", "max_gap_ms"):
        xs = sorted(r[key] for r in rows)
        out[key] = {
            "median": median(xs),
            "min": round(xs[0], 2),
            "max": round(xs[-1], 2),
        }
    return out


def beside_noise(alone: list[float], beside: list[float]) -> dict:
    """Median of the paired ratios beside / alone, against the spread the alone replies have among themselves."""
    ratio = statistics.median(b / a for a, b in zip(alone, beside, strict=True))
    mid = statistics.median(alone)
    spread = max(abs(x - mid) for x in alone) / mid
    return {
        "ratio": round(ratio, 4),
        "alone_spread": round(spread, 4),
        "within": abs(ratio - 1) <= spread,
    }


def call(port: int, method: str, path: str, body=None, headers=None) -> dict:
    data = (
        body
        if isinstance(body, bytes)
        else (json.dumps(body).encode() if body is not None else None)
    )
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=data,
        method=method,
        headers={"Content-Type": "application/json", **(headers or {})},
    )
    with urllib.request.urlopen(req, timeout=900) as resp:
        return json.load(resp)


def stream(port: int, messages: list, headers=None) -> dict:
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
        "POST",
        "/v1/chat/completions",
        body,
        {"Content-Type": "application/json", **(headers or {})},
    )
    resp = conn.getresponse()
    if resp.status != 200:
        raise RuntimeError(f"status {resp.status}: {resp.read()[:300]!r}")
    times, usage, stats, finished = [], None, None, False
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
        if ((ev.get("choices") or [{}])[0].get("delta") or {}).get("content"):
            times.append(time.perf_counter())
        usage = ev.get("usage") or usage
        stats = ev.get("x_yunshu") or stats
    conn.close()
    if not (finished and usage and len(times) > 2):
        raise RuntimeError("incomplete stream")
    n = usage["completion_tokens"]
    return {
        "ttft_ms": round((times[0] - t0) * 1000, 1),
        "decode_tps": round((n - 1) / (times[-1] - times[0]), 2),
        "max_gap_ms": round(
            max(b - a for a, b in zip(times, times[1:], strict=False)) * 1000, 1
        ),
        "tokens": n,
        "class": (stats or {}).get("class"),
        "cached": int(
            (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        ),
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def upload(port: int, lines: list[dict]) -> str:
    """The batch input file (multipart, purpose=batch)."""
    data = "\n".join(json.dumps(x) for x in lines)
    mark = "yunshuclassprobe"
    body = (
        f'--{mark}\r\nContent-Disposition: form-data; name="purpose"\r\n\r\nbatch\r\n'
        f'--{mark}\r\nContent-Disposition: form-data; name="file"; filename="in.jsonl"\r\n'
        f"Content-Type: application/jsonl\r\n\r\n{data}\r\n--{mark}--\r\n"
    ).encode()
    head = {"Content-Type": f"multipart/form-data; boundary={mark}"}
    return call(port, "POST", "/v1/files", body, head)["id"]


def done(port: int, batch: str) -> int:
    counts = call(port, "GET", f"/v1/batches/{batch}")["request_counts"]
    if counts["failed"]:
        raise RuntimeError(f"{counts['failed']} batch lines failed")
    return counts["completed"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=18995)
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--lines", type=int, default=200)
    ap.add_argument("--rate-lines", type=int, default=24)
    a = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import apc_restart_probe as probe
    from qwen4_spec67_paths import counters, document, stop

    os.makedirs(a.work, exist_ok=True)
    os.environ.update(
        YUNSHU_AUTH_DISABLED="1",
        YUNSHU_CONSOLE="0",
        YUNSHU_FILES_DIR=os.path.join(a.work, "files"),
    )

    def messages(system: str, question: str) -> list:
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": question},
        ]

    shared = document("Batch archive.", 1, 100)
    result: dict = {"failures": []}
    alone: list[dict] = []
    beside: list[dict] = []
    server = probe.serve(
        a.model,
        a.port,
        os.path.join(a.work, "home"),
        os.path.join(a.work, "server.log"),
    )
    try:
        with probe.heartbeat("request classes"):
            file_id = upload(
                a.port,
                [
                    {
                        "custom_id": f"line-{i}",
                        "method": "POST",
                        "url": "/v1/chat/completions",
                        "body": {
                            "model": "m",
                            "max_tokens": MAX_TOKENS,
                            "temperature": 0,
                            "chat_template_kwargs": {"enable_thinking": False},
                            "messages": messages(
                                shared, f"Write story number {i}, 250 words."
                            ),
                        },
                    }
                    for i in range(a.lines)
                ],
            )

            def chat(i: int) -> dict:
                text = document(f"Chat {i}.", 1000 + i, 100)
                return stream(a.port, messages(text, "Continue it, 250 words."))

            chat(-1)  # warm the kernels
            for i in range(a.reps):
                order = ("alone", "beside") if i % 2 == 0 else ("beside", "alone")
                for which in order:
                    if which == "alone":
                        alone.append(chat(2 * i))
                        continue
                    batch = call(
                        a.port,
                        "POST",
                        "/v1/batches",
                        {
                            "input_file_id": file_id,
                            "endpoint": "/v1/chat/completions",
                            "completion_window": "24h",
                        },
                    )["id"]
                    time.sleep(6)  # the batch is in the middle of a line
                    before = done(a.port, batch)
                    row = chat(2 * i + 1)
                    row["lines_before"] = before
                    row["lines_beside"] = done(a.port, batch) - before
                    beside.append(row)
                    call(a.port, "POST", f"/v1/batches/{batch}/cancel", {})
                    while (
                        call(a.port, "GET", f"/v1/batches/{batch}")["status"]
                        != "cancelled"
                    ):
                        time.sleep(0.5)
            head = {"X-Yunshu-Class": "background"}
            for name, extra, seed in (
                ("cached", {}, 2),
                ("not_stored", {"X-Yunshu-Cache-Store": "off"}, 3),
            ):
                system = document(f"Rate {name}.", seed, 100)
                t0 = time.perf_counter()
                rows = [
                    stream(
                        a.port, messages(system, f"Story {i}, 250 words."), head | extra
                    )
                    for i in range(a.rate_lines)
                ]
                wall = time.perf_counter() - t0
                result[f"rate_{name}"] = {
                    "lines_per_hour": round(3600 * len(rows) / wall),
                    "ttft_ms_median": median([r["ttft_ms"] for r in rows]),
                    "cached_median": median([r["cached"] for r in rows]),
                    "decode_tps_median": median([r["decode_tps"] for r in rows]),
                }
            result["counters"] = counters(a.port)
    finally:
        stop(server, 60)
    result["alone"], result["beside"] = summary(alone), summary(beside)
    for key in ("ttft_ms", "decode_tps"):
        result[f"{key}_beside_over_alone"] = beside_noise(
            [r[key] for r in alone], [r[key] for r in beside]
        )
    result["rows"] = {"alone": alone, "beside": beside}
    classed = alone[0]["class"] is not None
    if not all(r["lines_before"] for r in beside):
        result["failures"].append("the batch had not finished a line before a reply")
    # a line already on its last tokens may end as the chat arrives; two cannot
    if classed and any(r["lines_beside"] > 1 for r in beside):
        result["failures"].append("batch lines ran beside the chat")
    result["request_classes"] = classed
    result["complete"] = not result["failures"]
    Path(a.out).write_text(json.dumps(result, indent=1))
    print(
        json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=1),
        flush=True,
    )
    return 0 if result["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
