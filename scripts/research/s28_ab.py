"""SPEC-28 served A/B arm: start one Yunshu server from a source tree, load Qwen4, run the turn cells against it, stop it.

One job = one arm (``--tree`` and ``--set`` differ), so the lead's production-stop window runs the arms back to back:
base (main), branch with YUNSHU_AUX_SLICE_MS=0, branch with YUNSHU_AUX_SLICE_MS=40. Cells and analysis are the
step-1 ones (s28_coexist), pointed at this private server (no API key). The server is killed on every exit path.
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
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "python"))
import s28_coexist as sc  # noqa: E402

from yunshu_verify import paths as host  # noqa: E402

PY = host.PYTHON


def serve_cmd(port: int, sets: list[str]) -> list[str]:
    cmd = [
        PY,
        "-m",
        "yunshu_cli",
        "serve",
        "--host",
        "127.0.0.1",
        "--no-console",
        "--port",
        str(port),
    ]
    cmd += [
        "--models-dir",
        str(host.MODELS_PRIMARY),
        "--set",
        "YUNSHU_OBSERVE=true",
        "--set",
        "YUNSHU_AUTH_DISABLED=true",
        "--set",
        "YUNSHU_ALLOW_AUTO_LOAD=1",
    ]
    for s in sets:
        cmd += ["--set", s]
    return cmd


def wait_ready(url: str, proc: subprocess.Popen, budget_s: float) -> None:
    import httpx

    t0 = time.monotonic()
    while time.monotonic() - t0 < budget_s:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited rc={proc.returncode}")
        with contextlib.suppress(Exception):
            if httpx.get(url + "/health/ready", timeout=3).status_code == 200:
                return
        time.sleep(3)
    raise RuntimeError("server not ready in time")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--tree", required=True, help="source tree whose python/ is on PYTHONPATH"
    )
    ap.add_argument("--arm", required=True)
    ap.add_argument(
        "--set", action="append", default=[], help="KEY=VALUE for the server"
    )
    ap.add_argument("--port", type=int, default=18991)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument(
        "--cells",
        default="embedding,rerank,turn:voice(asr+tts):gpu,turn:doc(ocr+embed):gpu",
    )
    ap.add_argument("--arms", default="gpu")
    ap.add_argument("--no-sdk", action="store_true")
    ap.add_argument("--ready-s", type=float, default=600)
    a = ap.parse_args(argv)
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    url = f"http://127.0.0.1:{a.port}"
    log = work / f"server-{a.arm}.log"
    env = {
        k: v
        for k, v in _hermetic.scrub()[0].items()
        if not k.startswith(("ANTHROPIC_", "OPENAI_", "YUNSHU_"))
    }
    env.update(
        PYTHONPATH=str(Path(a.tree) / "python"),
        HF_HUB_OFFLINE="1",
        NO_PROXY="127.0.0.1",
    )
    with log.open("wb") as lf:
        proc = subprocess.Popen(
            serve_cmd(a.port, a.set),
            stdout=lf,
            stderr=subprocess.STDOUT,
            env=_hermetic.server_env(declared=env),
            start_new_session=True,
            cwd=a.tree,
        )
    rc = 1
    try:
        wait_ready(url, proc, a.ready_s)
        prod = sc.Prod(base=url, key_file=None)
        # load the main LLM (one short request) and keep it resident
        pm = prod.http.get(
            "/v1/models", timeout=10
        )  # preflight: auth + routing before any cell
        if pm.status_code != 200:
            print(f"preflight /v1/models failed: http {pm.status_code}", flush=True)
            return 4
        r = prod.http.post(
            "/v1/chat/completions",
            json={
                "model": sc.LLM_MODEL,
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 4,
            },
            timeout=900,
        )
        r.raise_for_status()
        only = {x for x in a.cells.split(",") if x}
        cells = []
        for arm in a.arms.split(","):
            if arm == "gpu":
                cells += sc.gpu_cells(prod, work, only)
            else:
                from s28_arms import arm_cells

                cells += arm_cells(arm, work, only, prod)
        if not cells:
            print("no cell matched", file=sys.stderr)
            return 3
        import threading

        def beat():  # a heartbeat line at least every 30 s (gpuq stall rule)
            while True:
                time.sleep(30)
                print(f"heartbeat {a.arm} {time.strftime('%H:%M:%S')}", flush=True)

        threading.Thread(target=beat, daemon=True).start()
        runner = sc.Runner(
            prod, sc.load_counter(prod), idle_s=5, idle_max_wait_s=120, out=Path(a.out)
        )
        runner.extra = {"arm": a.arm, "tree": a.tree, "sets": a.set}
        failed = 0
        for i, c in enumerate(cells):
            rec = runner.run(c)
            failed += 0 if rec["ok"] else 1
            if i == 0 and not rec["ok"]:
                return 2
        sdk = (
            HERE.parent.parent
        )  # real-use turn through the Agent SDK against this server
        if not a.no_sdk:
            subprocess.run(
                [
                    str(host.BUILD_ROOT / "tmp/s28-sdk-venv/bin/python"),
                    str(HERE / "s28_sdk_turn.py"),
                    "--base",
                    url,
                    "--image",
                    str(work / "screenshot.png"),
                    "--out",
                    str(Path(a.out).with_suffix(".sdk.jsonl")),
                    "--label",
                    a.arm,
                ],
                check=False,
                timeout=900,
            )
        _ = sdk
        print(
            f'{{"complete": true, "arm": "{a.arm}", "cells": {len(cells)}, "failed": {failed}}}',
            flush=True,
        )
        rc = 1 if failed else 0
        return rc
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        with contextlib.suppress(Exception):
            proc.wait(30)


if __name__ == "__main__":
    raise SystemExit(main())
