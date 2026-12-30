#!/usr/bin/env python3
"""Decode speed of one served model by workload: English, Chinese and JSON-schema answers (B-216, B-217, B-408).

One ``yunshu serve`` of this tree (isolated HOME, loopback), one request at a time on /v1/chat/completions. Records
the engine's own decode tok/s and drafting counts from ``x_yunshu``; a request that fails fails the job, so a Chinese
prompt that errors with drafting on shows as the job's error.

    python scripts/research/workload_speed_probe.py MODEL_DIR --out FILE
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
import contextlib
import json
import os
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request

ITEMS = {
    "en": [
        "Explain in detail how a hash table handles collisions, with an example.",
        "Describe how TCP sets up and closes a connection, step by step.",
        "Write a short story about a lighthouse keeper who finds a letter.",
    ],
    "zh": [
        "請詳細說明雜湊表如何處理碰撞，並舉一個例子。",
        "請逐步說明 TCP 如何建立與關閉連線。",
        "請寫一個燈塔看守人發現一封信的短篇故事。",
    ],
    "json": [
        "List six well known sorting algorithms with their average complexity.",
        "Give eight countries with their capitals and continents.",
        "Describe five common HTTP status codes.",
    ],
}
SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "value": {"type": "string"},
                    "note": {"type": "string"},
                },
                "required": ["name", "value", "note"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["items"],
    "additionalProperties": False,
}


def payload(kind: str, prompt: str, temperature: float | None) -> dict:
    body = {
        "model": "m",
        "max_tokens": 600,
        "messages": [{"role": "user", "content": prompt}],
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if temperature is not None:
        body["temperature"] = temperature
    if kind == "json":
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "answer", "schema": SCHEMA, "strict": True},
        }
    return body


def row(kind: str, sampling: str, reply: dict) -> dict:
    stats = reply.get("x_yunshu") or {}
    spec = stats.get("speculative") or {}
    return {
        "kind": kind,
        "sampling": sampling,
        "tokens": reply["usage"]["completion_tokens"],
        "tps": stats.get("decode_tps"),
        "drafted": spec.get("drafted"),
        "accepted": spec.get("accepted"),
        "mode": spec.get("mode"),
        "finish": reply["choices"][0]["finish_reason"],
    }


def summary(rows: list[dict]) -> str:
    cells: dict = {}
    for r in rows:
        cells.setdefault((r["kind"], r["sampling"]), []).append(r)
    lines = []
    for (kind, sampling), cell in sorted(cells.items()):
        speeds = [r["tps"] for r in cell if r["tps"]]
        drafted = sum(r["drafted"] or 0 for r in cell)
        accepted = sum(r["accepted"] or 0 for r in cell)
        lines.append(
            f"{kind:5s} {sampling:8s} n {len(cell)}  tok/s {statistics.median(speeds) if speeds else 0:.1f}  "
            f"drafted {drafted} accepted {accepted}  mode {cell[0]['mode']}"
        )
    return "\n".join(lines)


def post(url: str, body: dict) -> dict:
    req = urllib.request.Request(
        url + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"content-type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as response:
        return json.loads(response.read())


def wait_ready(url: str, proc, secs: int = 300) -> None:
    for _ in range(secs):
        if proc.poll() is not None:
            raise RuntimeError(f"server exited rc={proc.returncode}")
        try:
            urllib.request.urlopen(url + "/health/ready", timeout=2)
            return
        except Exception:  # noqa: BLE001
            time.sleep(1)
    raise RuntimeError("server not ready")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=18998)
    ap.add_argument("--reps", type=int, default=2)
    a = ap.parse_args()
    tree = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    env = dict(
        _hermetic.scrub()[0],
        HOME=tempfile.mkdtemp(prefix="speed-home-"),
        PYTHONPATH=os.path.join(tree, "python"),
        YUNSHU_AUTH_DISABLED="true",
        HF_HUB_OFFLINE="1",
    )
    with open(a.out + ".server.log", "w") as log:
        proc = subprocess.Popen(
            [sys.executable, "-m", "yunshu_cli", "serve", "--model", a.model]
            + ["--host", "127.0.0.1", "--port", str(a.port), "--no-console"],
            cwd=tree,
            env=_hermetic.server_env(declared=env),
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    url = f"http://127.0.0.1:{a.port}"
    rows: list = []
    try:
        wait_ready(url, proc)
        post(url, payload("en", ITEMS["en"][0], 0))  # warm up
        for _ in range(a.reps):
            for sampling, temperature in (("greedy", 0.0), ("default", None)):
                for kind, prompts in ITEMS.items():
                    for prompt in prompts:
                        reply = post(url, payload(kind, prompt, temperature))
                        rows.append(row(kind, sampling, reply))
    finally:
        with contextlib.suppress(Exception):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        with open(a.out, "w") as f:
            json.dump(rows, f, indent=1)
    print(summary(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
