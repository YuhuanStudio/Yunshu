"""Runtime reachability of every function in the two ``gdn_prework`` trees on SERVED requests (MODM N3 / EC10, F14).

  python modm_prework_reach.py MODEL_DIR PORT OUT_DIR

Runs the real server in this process (main thread) with ``sys.monitoring`` counting every call into the two files, and a
client thread that sends the request mix a deployment sees (short and long prompts, streaming, a repeat that hits the prefix
cache, a constrained-length reply, 3 concurrent streams) and then writes OUT_DIR/reach.json
({file: {qualname: calls}}, every ``def`` of the file listed, zero = not reached by this mix) and exits. Run through gpuq,
once on the 27B (oMLX tree) and once on Flash-Next (q4 tree); a function is dead for a family only when it is 0 in the
family's own run AND the other family's run proves its live half elsewhere (PARITY.tsv).
"""

from __future__ import annotations

import ast
import json
import os
import sys
import threading
import time
import urllib.request
from collections import Counter
from pathlib import Path

KERNELS = Path(__file__).resolve().parents[2] / "python" / "yunshu_engine" / "kernels"
TARGETS = {
    "omlx": (KERNELS / "omlx" / "gdn_prework.py").resolve(),
    "omlx_q4": (KERNELS / "omlx_q4" / "gdn_prework.py").resolve(),
}
COUNTS: dict[str, Counter] = {"omlx": Counter(), "omlx_q4": Counter()}
_BY_FILE = {str(path): name for name, path in TARGETS.items()}


def start_monitor() -> None:
    mon = sys.monitoring
    tool = mon.PROFILER_ID
    mon.use_tool_id(tool, "modm-reach")

    def on_start(code, offset):
        name = _BY_FILE.get(code.co_filename)
        if name is None:
            return mon.DISABLE  # other files cost nothing after the first call
        COUNTS[name][code.co_qualname] += 1
        return None

    mon.register_callback(tool, mon.events.PY_START, on_start)
    mon.set_events(tool, mon.events.PY_START)


def all_defs(path: Path) -> list[str]:
    out: list[str] = []

    def walk(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                q = f"{prefix}{child.name}"
                out.append(q)
                walk(child, f"{q}.<locals>.")
            elif isinstance(child, ast.ClassDef):
                walk(child, f"{prefix}{child.name}.")
            else:
                walk(child, prefix)

    walk(ast.parse(path.read_text()), "")
    return out


def post(base: str, body: dict, stream: bool = False) -> str:
    req = urllib.request.Request(
        base + "/v1/chat/completions",
        json.dumps(body).encode(),
        {"content-type": "application/json"},
    )
    return urllib.request.urlopen(req, timeout=900).read().decode()


def client(port: int, out: Path) -> None:
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(600):
            try:
                if (
                    urllib.request.urlopen(base + "/health/ready", timeout=3).status
                    == 200
                ):
                    break
            except Exception:
                time.sleep(2)
        short = [{"role": "user", "content": "Write two sentences about the sea."}]
        long_text = " ".join(
            f"Item {i}: the quick brown fox number {i} jumps over lazy dog {i * 7}."
            for i in range(900)
        )
        long = [
            {
                "role": "user",
                "content": long_text + "\nSummarise the list in one sentence.",
            }
        ]
        base_body = {"model": "m", "max_tokens": 64, "temperature": 0}
        post(base, {**base_body, "messages": short})
        post(base, {**base_body, "messages": short, "stream": True})
        post(base, {**base_body, "messages": long})
        post(base, {**base_body, "messages": long})  # prefix-cache hit
        post(
            base,
            {
                **base_body,
                "messages": long[:1]
                + [
                    {"role": "assistant", "content": "ok"},
                    {"role": "user", "content": "Again, briefly."},
                ],
            },
        )
        threads = [
            threading.Thread(
                target=post,
                args=(
                    base,
                    {
                        **base_body,
                        "messages": short,
                        "max_tokens": 96,
                        "stream": bool(i % 2),
                    },
                ),
            )
            for i in range(3)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        post(
            base, {**base_body, "messages": short, "temperature": 0.8, "max_tokens": 48}
        )
    finally:
        result = {}
        for name, path in TARGETS.items():
            result[name] = {q: int(COUNTS[name].get(q, 0)) for q in all_defs(path)}
        out.mkdir(parents=True, exist_ok=True)
        (out / "reach.json").write_text(json.dumps(result, indent=1))
        print("reach.json written", flush=True)
        os._exit(0)


def main() -> None:
    model, port, out = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
    start_monitor()
    threading.Thread(target=client, args=(port, out), daemon=True).start()
    sys.argv = ["yunshu_cli", "serve", "--model", model, "--port", str(port)]
    from yunshu_cli import main as cli_main

    cli_main()


if __name__ == "__main__":
    main()
