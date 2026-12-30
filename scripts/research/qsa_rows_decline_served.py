"""Which row-contract condition keeps packed Qwen4 steps off the batched QSA selection, and what it costs (run under gpuq).

    qsa_rows_decline_served.py --repo CHECKOUT --model DIR --work DIR --out F.json

Serves CHECKOUT on a test port and drives, in turn: four concurrent short chats, four concurrent tool-result turns, one long
prompt alone, and four concurrent long prompts (``--reps`` times, each with its own text so no turn reuses another's cache).
After each phase it prints what the ``qsa`` counters of ``GET /v1/yunshu/status`` gained, and the phase's TTFT and decode rate.
Any request error or a phase without output fails the run (exit 1).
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
import concurrent.futures as cf
import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROWS = 4
TOOL = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a file",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
}


def free_port() -> int:
    for port in range(18998, 18989, -1):
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind(("127.0.0.1", port))
            except OSError:
                continue
        return port
    raise SystemExit("no free port in 18990-18999")


def counters(status: dict) -> dict[str, int]:
    return {
        name: int(entry.get("count", 0))
        for name, entry in (status.get("optimizations") or {}).items()
        if "qsa" in name
    }


def gained(before: dict[str, int], after: dict[str, int]) -> dict[str, int]:
    return {
        k: n - before.get(k, 0)
        for k, n in sorted(after.items())
        if n != before.get(k, 0)
    }


def summarize(results: list[dict]) -> dict:
    """TTFT mean and max, and the phase's decode rate: all output tokens past each first one over first token to last end."""
    ttft = [r["first"] - r["sent"] for r in results]
    span = max(r["end"] for r in results) - min(r["first"] for r in results)
    decoded = sum(r["tokens"] - 1 for r in results)
    return {
        "requests": len(results),
        "ttft_mean_s": round(sum(ttft) / len(ttft), 3),
        "ttft_max_s": round(max(ttft), 3),
        "prompt_tokens": sum(r["prompt_tokens"] for r in results),
        "output_tokens": sum(r["tokens"] for r in results),
        "decode_tok_s": round(decoded / span, 2) if span > 0 else 0.0,
        "sha": [r["sha"] for r in results],
    }


def long_text(marker: str, lines: int) -> str:
    body = "\n".join(
        f"{marker} item {i}: the shelf holds {i * 7 % 101} boxes of part {i}."
        for i in range(lines)
    )
    return f"Inventory {marker}:\n{body}\nDescribe the inventory in prose, at length."


def phase_messages(phase: str, rep: int, lines: int) -> list[list[dict]]:
    """The requests of one phase; a phase of one row returns one list of messages."""
    if phase == "short4":
        return [
            [{"role": "user", "content": f"Write a long story about river {rep}-{i}."}]
            for i in range(ROWS)
        ]
    if phase == "tool4":
        return [
            [
                {"role": "user", "content": f"What does notes{rep}-{i}.txt say?"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": json.dumps({"path": f"notes{i}.txt"}),
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_1",
                    "content": long_text(f"T{rep}-{i}", 40),
                },
            ]
            for i in range(ROWS)
        ]
    n = 1 if phase == "long1" else ROWS
    return [
        [{"role": "user", "content": long_text(f"{phase}-{rep}-{i}", lines)}]
        for i in range(n)
    ]


def model_name(port: int) -> str:
    """The one model the started server lists: a chat request has to name it."""
    url = f"http://127.0.0.1:{port}/v1/models"
    listed = json.load(urllib.request.urlopen(url, timeout=30))["data"]
    return listed[0]["id"]


def request_body(model: str, messages: list[dict], max_tokens: int) -> dict:
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if any(m["role"] == "tool" for m in messages):
        body["tools"] = [TOOL]
    return body


def stream(port: int, model: str, messages: list[dict], max_tokens: int) -> dict:
    body = request_body(model, messages, max_tokens)
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    sent = time.perf_counter()
    first, text, usage = None, [], None
    with urllib.request.urlopen(request, timeout=600) as response:
        for line in response:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            if "error" in chunk:
                raise RuntimeError(f"stream error: {chunk['error']}")
            usage = chunk.get("usage") or usage
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                got = delta.get("content") or delta.get("reasoning_content")
                if got or delta.get("tool_calls"):
                    first = first or time.perf_counter()
                    text.append(got or json.dumps(delta["tool_calls"]))
    if first is None or not usage:
        raise RuntimeError("a request ended with no output or no usage")
    return {
        "sent": sent,
        "first": first,
        "end": time.perf_counter(),
        "tokens": int(usage["completion_tokens"]),
        "prompt_tokens": int(usage["prompt_tokens"]),
        "sha": hashlib.sha256("".join(text).encode()).hexdigest()[:12],
    }


def status(port: int) -> dict:
    return json.load(
        urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/yunshu/status", timeout=30)
    )


def listeners(port: int) -> list[int]:
    """The processes listening on ``port``, on any address."""
    got = subprocess.run(
        ["/usr/sbin/lsof", "-t", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN"],
        capture_output=True,
        text=True,
    )
    return [int(pid) for pid in got.stdout.split()]


def own(pids: list[int], group: int) -> bool:
    """Whether the port's listeners are the server this run started (its own process group) and nobody else. A
    resident server on every address leaves a bind to 127.0.0.1 possible and would be sent this run's requests."""
    if not pids:
        return False
    foreign = [pid for pid in pids if os.getpgid(pid) != group]
    if foreign:
        raise RuntimeError(f"the port belongs to another process too: {foreign}")
    return True


def wait_up(proc: subprocess.Popen, port: int, timeout: float = 600.0) -> None:
    """Until the server answers. No request leaves before the port's only listener is the server started here."""
    end = time.time() + timeout
    while time.time() < end:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited rc={proc.returncode}")
        if own(listeners(port), proc.pid):
            try:
                url = f"http://127.0.0.1:{port}/health"
                urllib.request.urlopen(url, timeout=3).read()
                return
            except OSError:
                pass
        time.sleep(2)
    raise RuntimeError("server did not come up")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--lines", type=int, default=260)
    ap.add_argument("--max-tokens", type=int, default=200)
    args = ap.parse_args(argv)
    work = Path(args.work)
    (work / "home").mkdir(parents=True, exist_ok=True)
    port = free_port()
    env = {
        **_hermetic.scrub()[0],
        "HOME": str(work / "home"),
        "PYTHONPATH": str(Path(args.repo) / "python"),
    }
    with open(work / "server.log", "wb") as log:
        proc = subprocess.Popen(
            [sys.executable, "-m", "yunshu_cli", "serve", "-m", args.model]
            + ["--port", str(port)],
            env=_hermetic.server_env(declared=env),
            cwd=args.repo,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        report: dict = {"repo": args.repo, "phases": {}}
        try:
            wait_up(proc, port)
            model = model_name(port)
            stream(port, model, [{"role": "user", "content": "Say hello."}], 8)
            plan = [("short4", 1), ("tool4", 1), ("long1", 1), ("long4", args.reps)]
            for phase, reps in plan:
                before = counters(status(port))
                runs = []
                for rep in range(reps):
                    batch = phase_messages(phase, rep, args.lines)
                    with cf.ThreadPoolExecutor(len(batch)) as pool:
                        done = list(
                            pool.map(
                                lambda m: stream(port, model, m, args.max_tokens), batch
                            )
                        )
                    runs.append(summarize(done))
                delta = gained(before, counters(status(port)))
                report["phases"][phase] = {"runs": runs, "counters": delta}
                print(phase, json.dumps(report["phases"][phase]), flush=True)
            report["status_optimizations"] = status(port).get("optimizations")
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
    Path(args.out).write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
