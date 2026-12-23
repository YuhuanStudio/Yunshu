"""N simultaneous requests sharing a long prefix (SPEC-74; run under gpuq): TTFT and prefilled tokens per cell.

    qwen4_singleflight.py --model DIR --work DIR [--cells 16k:4:shared,64k:4:control,64k:4:cancel] --out F.json

One server serves every cell; each cell's text starts with its own marker, so no cell hits another cell's checkpoints. Kinds:
``shared`` = every prompt is the same prefix plus its own question; ``control`` = no common prefix; ``cancel`` = shared, and the
first request disconnects ``--cancel-after`` s after it was sent (mid-prefill). Any other request error fails the run (exit 1).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import http.client
import itertools
import json
import os
import signal
import socket
import sys
import threading
import time
import urllib.request
from pathlib import Path

DEFAULT_CELLS = (
    "16k:2:shared,16k:4:shared,16k:8:shared,64k:2:shared,64k:4:shared,64k:8:shared,"
    "16k:2:control,16k:4:control,16k:8:control,64k:2:control,64k:4:control,64k:8:control,"
    "16k:2:cancel,16k:4:cancel,16k:8:cancel,64k:2:cancel,64k:4:cancel,64k:8:cancel"
)


def parse_cells(text: str) -> list[tuple[int, int, str]]:
    out = []
    for part in text.split(","):
        ctx, n, kind = part.split(":")
        if kind not in ("shared", "control", "cancel", "release"):
            raise ValueError(f"unknown cell kind {kind!r}")
        out.append((int(ctx.lower().removesuffix("k")) * 1024, int(n), kind))
    return out


def _waits(port: int) -> int:
    url = f"http://127.0.0.1:{port}/v1/yunshu/status"
    status = json.load(urllib.request.urlopen(url, timeout=30))
    entry = (status.get("optimizations") or {}).get("apc_prefix_wait") or {}
    return int(entry.get("count", 0))


def summarize(rows: list[dict]) -> dict:
    """Over the requests that were meant to finish: TTFT spread and the tokens prefilled (prompt - cached)."""
    done = [r for r in rows if not r.get("cancelled")]
    ttft = sorted(r["ttft"] for r in done)
    return {
        "requests": len(done),
        "ttft_min": round(ttft[0], 2),
        "ttft_mean": round(sum(ttft) / len(ttft), 2),
        "ttft_max": round(ttft[-1], 2),
        "prompt_tokens": sum(r["prompt_tokens"] for r in done),
        "cached_tokens": sum(r["cached"] for r in done),
        "prefilled_tokens": sum(r["prompt_tokens"] - r["cached"] for r in done),
    }


def free_port() -> int:
    """The first free port of 18990-18999: another line's server may hold one."""
    for port in range(18995, 18989, -1):
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind(("127.0.0.1", port))
            except OSError:
                continue
        return port
    raise SystemExit("no free port in 18990-18999")


def rate(marks: list[tuple[float, int]], start: float, end: float) -> float:
    """Characters per second of a stream between two times, from (arrival, length) marks."""
    if end <= start:
        return 0.0
    return sum(n for t, n in marks if start < t <= end) / (end - start)


class Bystander(threading.Thread):
    """A short request that is already decoding when a cell's burst arrives; its text rate shows what the burst costs
    a running row. It reads until ``stop`` and fails the run if it ends on its own."""

    def __init__(self, port: int, tag: str) -> None:
        super().__init__(daemon=True)
        self.port, self.marks, self.stop = port, [], threading.Event()
        self.first, self.error = threading.Event(), ""
        # a raw continuation of a number list that ignores EOS: a chat turn can end on its own after a few lines
        self.body = json.dumps(
            {
                "model": "m",
                "prompt": f"{tag}\n" + "".join(f"{i}\n" for i in range(1, 41)),
                "max_tokens": 20000,
                "temperature": 0,
                "stream": True,
                "ignore_eos": True,
            }
        )

    def run(self) -> None:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=900)
        try:
            conn.request(
                "POST",
                "/v1/completions",
                self.body,
                {"Content-Type": "application/json"},
            )
            resp = conn.getresponse()
            for raw in resp:
                if self.stop.is_set():
                    return
                line = raw.decode().strip()
                if not line.startswith("data:") or line.endswith("[DONE]"):
                    continue
                choice = (json.loads(line[5:]).get("choices") or [{}])[0]
                text = choice.get("text") or ""
                if text:
                    self.marks.append((time.perf_counter(), len(text)))
                    self.first.set()
            self.error = "the running row ended before the cell did"
        except Exception as exc:  # reported by the caller
            self.error = repr(exc)
        finally:
            self.first.set()
            conn.close()


def longest_gap(marks: list[float], start: float, end: float) -> float:
    """The longest pause of a stream that overlaps the window, from the arrival times of its pieces."""
    return max(
        (t1 - t0 for t0, t1 in itertools.pairwise(marks) if t1 > start and t0 < end),
        default=0.0,
    )


def stream(
    port: int,
    prompt: str,
    max_tokens: int,
    cancel_after: float = 0.0,
    marks: list[float] | None = None,
) -> dict:
    body = json.dumps(
        {
            "model": "m",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
            # a leader whose pauses are read must still be streaming when its followers are released
            "ignore_eos": marks is not None,
        }
    )
    t0 = time.perf_counter()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=900)
    conn.request(
        "POST", "/v1/chat/completions", body, {"Content-Type": "application/json"}
    )
    if cancel_after:
        time.sleep(cancel_after)
        conn.close()
        return {"cancelled": True}
    resp = conn.getresponse()
    if resp.status != 200:
        raise RuntimeError(f"status {resp.status}: {resp.read()[:300]!r}")
    first, usage, finished = None, None, False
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
        if delta.get("content") or delta.get("reasoning_content"):
            if first is None:
                first = time.perf_counter()
            if marks is not None:
                marks.append(time.perf_counter())
        usage = ev.get("usage") or usage
    conn.close()
    if not (finished and first and usage):
        raise RuntimeError(
            f"incomplete stream: finished={finished} first={first} usage={usage}"
        )
    return {
        "ttft": first - t0,
        "wall": time.perf_counter() - t0,
        "prompt_tokens": usage["prompt_tokens"],
        "cached": int(
            (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        ),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--cells", default=DEFAULT_CELLS)
    ap.add_argument("--stagger", type=float, default=0.05)
    ap.add_argument("--cancel-after", type=float, default=2.0)
    ap.add_argument("--max-tokens", type=int, default=16)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    a.port = a.port or free_port()
    cells = parse_cells(a.cells)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import apc_restart_probe as probe
    import prompt_len

    os.environ.update(
        YUNSHU_DEBUG_ROUTES="1",
        YUNSHU_AUTH_DISABLED="1",
        YUNSHU_APC_DISK="0",
        YUNSHU_CONSOLE="0",
    )
    tok = prompt_len.load_tokenizer(a.model)
    home = os.path.join(a.work, "home")
    os.makedirs(home, exist_ok=True)
    p = probe.serve(a.model, a.port, home, os.path.join(a.work, "s.log"))
    result: dict = {"cells": [], "complete": False}
    try:
        with probe.heartbeat("singleflight"):
            for index, (ctx, n, kind) in enumerate(cells):
                base = probe.make_prompt(tok, ctx - 256)
                if kind == "control":
                    prompts = [
                        f"cell {index} row {i} {base} Question {i}: reply ok."
                        for i in range(n)
                    ]
                else:
                    prompts = [
                        f"cell {index} {base} Question {i}: name item{i} and reply ok."
                        for i in range(n)
                    ]
                by = Bystander(a.port, f"cell {index}")
                by.start()
                if not by.first.wait(120) or by.error:
                    raise RuntimeError(f"running row did not start: {by.error}")
                time.sleep(3.0)
                before = _waits(a.port)
                burst = time.perf_counter()
                leader_marks: list[float] = []
                with cf.ThreadPoolExecutor(n) as ex:
                    futs = []
                    for i, pr in enumerate(prompts):
                        cancel = a.cancel_after if kind == "cancel" and i == 0 else 0.0
                        lead = kind == "release" and i == 0
                        futs.append(
                            ex.submit(
                                stream,
                                a.port,
                                pr,
                                1500 if lead else a.max_tokens,
                                cancel,
                                leader_marks if lead else None,
                            )
                        )
                        time.sleep(a.stagger)
                    rows = [f.result() for f in futs]
                done = time.perf_counter()
                by.stop.set()
                if by.error:
                    raise RuntimeError(f"running row: {by.error}")
                cell = {
                    "ctx": ctx,
                    "n": n,
                    "kind": kind,
                    "waits": _waits(a.port) - before,
                    "leader_ttft": None
                    if rows[0].get("cancelled")
                    else round(rows[0]["ttft"], 2),
                    "follower_ttft_mean": round(
                        sum(r["ttft"] for r in rows[1:]) / (len(rows) - 1), 2
                    ),
                    "running_chars_s_before": round(
                        rate(by.marks, burst - 2.0, burst), 1
                    ),
                    "running_chars_s_during": round(rate(by.marks, burst, done), 1),
                    "running_gap_max_s": round(
                        max(
                            (
                                t1 - t0
                                for (t0, _), (t1, _) in itertools.pairwise(by.marks)
                                if t1 > burst and t0 < done
                            ),
                            default=0.0,
                        ),
                        2,
                    ),
                    **summarize(rows),
                }
                if kind == "release":
                    # from the leader's first token to the last follower's: the restores run in between
                    start = leader_marks[0]
                    end = burst + max(r["ttft"] for r in rows[1:]) + a.stagger * n
                    if leader_marks[-1] < end:
                        raise RuntimeError(
                            "the leader ended before its followers began"
                        )
                    cell["release_leader_gap_s"] = round(
                        longest_gap(leader_marks, start, end), 2
                    )
                    cell["release_running_gap_s"] = round(
                        longest_gap([t for t, _ in by.marks], start, end), 2
                    )
                cell["rows"] = rows
                result["cells"].append(cell)
                print(
                    json.dumps({k: v for k, v in cell.items() if k != "rows"}),
                    flush=True,
                )
        result["complete"] = True
    finally:
        os.killpg(p.pid, signal.SIGKILL)
        if a.out:
            Path(a.out).write_text(json.dumps(result, indent=1))
    return 0 if result["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
