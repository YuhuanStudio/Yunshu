"""Real-engine evidence for the console request detail (run through gpuq, priority 2).

    gpuq submit --label con-req-story --timeout 40 -- python scripts/research/console_req_story.py RUN

Starts the real engine and the console process, drives a bursty load (concurrent long streams so
requests queue, repeated 8K prompts so the prefix cache hits, tool calls, a cancel), then opens the
Requests page of the console in desktop / phone, light / dark, en / zh-TW and screenshots the detail
sheet of finished requests (frontend/scripts/req-story-shots.mjs).

Output: frontend/evidence/req-story/RUN/*.png and summary.json (metadata only, never prompt text).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import console_review as cr  # noqa: E402

ROOT = cr.ROOT
sys.path.insert(0, str(ROOT / "python"))
from yunshu_verify import paths as host  # noqa: E402  (machine paths: one source)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--model", default=cr.MODEL)
    ap.add_argument("--engine-port", type=int, default=18992)
    ap.add_argument("--console-port", type=int, default=18993)
    ap.add_argument("--startup-timeout", type=float, default=420)
    a = ap.parse_args()
    out = ROOT / "frontend" / "evidence" / "req-story" / a.run
    out.mkdir(parents=True, exist_ok=True)
    home = host.BUILD_ROOT / "console-review" / f"req-story-{a.run}"
    home.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "HOME": str(home),
        "PYTHONPATH": str(ROOT / "python"),
        "YUNSHU_CONSOLE_DB": str(home / "history.sqlite"),
        "YUNSHU_CONSOLE_PORT": str(a.console_port),
    }
    engine = f"http://127.0.0.1:{a.engine_port}"
    console = f"http://127.0.0.1:{a.console_port}"
    eng = None
    try:
        build = subprocess.run(
            ["node", "./node_modules/vite/bin/vite.js", "build"],
            cwd=ROOT / "frontend",
            capture_output=True,
            text=True,
            env={**env, "DOCS_PYTHON": sys.executable},
        )
        if build.returncode:
            print("FAIL frontend build\n" + build.stderr[-800:])
            return 1
        log = open(home / "engine.log", "wb")  # noqa: SIM115
        eng = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "yunshu_cli",
                "serve",
                "-m",
                a.model,
                "--port",
                str(a.engine_port),
            ],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        t0 = time.time()
        while True:
            if eng.poll() is not None:
                print("FAIL engine exited early")
                return 1
            if time.time() - t0 > a.startup_timeout:
                print("FAIL engine did not come up")
                return 1
            try:
                if cr._get(f"{engine}/health", 3).get("status") and cr._get(
                    f"{console}/v1/yunshu/console", 3
                ).get("up"):
                    break
            except Exception:  # noqa: BLE001
                time.sleep(1.0)
        model_id = cr._get(f"{engine}/v1/models")["data"][0]["id"]
        print(f"engine up in {time.time() - t0:.0f}s, model {model_id}", flush=True)
        warm: list[dict] = []
        cr._request(engine, model_id, cr.Action(0, "short"), warm)
        # Three bursts: a cold 8K prompt, then the same prompt twice more (prefix hits) next to long
        # streams that make the later requests queue, a tool call and one cancel.
        results: list[dict] = []
        p8k = {"tokens": 8000, "family": "a"}
        plan = [
            (0, "p8k", p8k),
            (6, "long", {"max_tokens": 400}),
            (6, "long", {"max_tokens": 400}),
            (7, "p8k", p8k),
            (7, "short", {}),
            (8, "tool", {}),
            (20, "long", {"max_tokens": 300}),
            (20, "p8k", p8k),
            (21, "short", {}),
            (21, "cancel", {"after_events": 20}),
            (22, "p8k", {"tokens": 8000, "family": "b"}),
            (45, "short", {}),
            (45, "long", {"max_tokens": 200}),
        ]
        start = time.time()
        threads = []
        for at, kind, params in plan:
            while time.time() - start < at:
                time.sleep(0.1)
            th = threading.Thread(
                target=cr._request,
                args=(engine, model_id, cr.Action(at, kind, params), results),
                daemon=True,
            )
            th.start()
            threads.append(th)
        for th in threads:
            th.join(timeout=300)
        time.sleep(6)  # the console process polls the ring every few seconds
        shots = subprocess.run(
            [
                "node",
                "scripts/req-story-shots.mjs",
                "--base",
                console,
                "--out",
                str(out),
            ],
            cwd=ROOT / "frontend",
            capture_output=True,
            text=True,
            timeout=900,
        )
        print(shots.stdout[-3000:], shots.stderr[-1500:])
        recent = cr._get(f"{engine}/v1/yunshu/requests/recent?limit=64")
        meta = [
            {
                k: r.get(k)
                for k in (
                    "request_id",
                    "path",
                    "status",
                    "prompt_tokens",
                    "cached_tokens",
                    "completion_tokens",
                    "speculative",
                    "cache",
                    "reasons",
                    "ttft_ms",
                    "decode_tps",
                    "queue_wait_ms",
                    "offsets_ms",
                )
            }
            for r in recent["data"]
        ]
        (out / "summary.json").write_text(
            json.dumps(
                {"requests": results, "ring": meta, "shots_rc": shots.returncode},
                indent=1,
            )
        )
        return shots.returncode
    finally:
        if eng is not None and eng.poll() is None:
            eng.terminate()
            try:
                eng.wait(30)
            except subprocess.TimeoutExpired:
                eng.kill()


if __name__ == "__main__":
    raise SystemExit(main())
