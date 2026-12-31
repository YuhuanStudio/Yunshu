"""One gpuq job: engine up, real traffic, console captures in three languages, engine down.

    scripts/dev/gpuq run --label docs-shots -- python scripts/docs/console_shots_run.py MODEL_DIR

The engine and the console run with an isolated HOME (API keys, history), so the pages show only what this
run produced. Ports 18990 (engine) and 18991 (console).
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

import concurrent.futures as cf
import contextlib
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENGINE, CONSOLE = 18990, 18991

PROMPTS = [
    "Explain prefix reuse in a KV cache in three sentences.",
    "Write a Python function that merges two sorted lists, with a short docstring.",
    "Summarize the trade-offs between speculative decoding and plain decoding.",
    "What is the difference between a mutex and a semaphore?",
    "Give me a one-paragraph summary of how the Apple M-series unified memory helps local inference.",
    "Write a haiku about a quiet server room.",
]
SYSTEM = (
    "You are a concise engineering assistant. "
    + "Answer precisely and avoid filler. " * 40
)


def post(key: str, body: dict, timeout: float = 600) -> dict:
    req = urllib.request.Request(
        f"http://127.0.0.1:{ENGINE}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def chat(key: str, model: str, prompt: str, max_tokens: int = 220) -> int:
    out = post(
        key,
        {
            "model": model,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": prompt},
            ],
        },
    )
    n = out["usage"]["completion_tokens"]
    if n < 8:
        raise SystemExit(f"warm request produced {n} tokens")
    return n


def wait_ready(proc: subprocess.Popen, timeout: float = 900) -> None:
    end = time.time() + timeout
    while time.time() < end:
        if proc.poll() is not None:
            raise SystemExit(f"engine exited rc={proc.returncode}")
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{ENGINE}/v1/models", timeout=3
            ):
                return
        except Exception as exc:  # noqa: BLE001 - 401 also means up
            if getattr(exc, "code", None) in (401, 403):
                return
            time.sleep(3)
    raise SystemExit("engine not ready")


def main(model: str) -> int:
    home = Path("/Volumes/P5Plus/yunshu-scratch/docs-shots-home")
    home.mkdir(parents=True, exist_ok=True)
    env = {
        **_hermetic.scrub()[0],
        "PLAYWRIGHT_BROWSERS_PATH": str(Path.home() / "Library/Caches/ms-playwright"),
        "HOME": str(home),
        "YUNSHU_DEBUG_ROUTES": "1",
        "YUNSHU_AUTH_DISABLED": "1",
        "PYTHONPATH": str(ROOT / "python"),
    }
    for k in ("YUNSHU_AUTH_TOKEN", "YUNSHU_MODEL"):
        env.pop(k, None)
    os.environ["HOME"] = str(home)
    sys.path.insert(0, str(ROOT / "python"))
    from yunshu_gateway.security.key_store import KeyStore  # noqa: PLC0415

    (home / ".yunshu" / "keys.json").unlink(missing_ok=True)
    store = KeyStore(home / ".yunshu" / "keys.json")
    _, key = store.create("agent-client", ["infer"])
    _, key2 = store.create("playground", ["infer"])
    _, key3 = store.create("ci-runner", ["infer"], quotas={})
    procs: list[subprocess.Popen] = []

    def interrupted(sig, _frame):
        raise SystemExit(128 + sig)

    # gpuq stops jobs with SIGTERM; detached engine/console groups still need the finally block.
    previous = signal.signal(signal.SIGTERM, interrupted)
    try:
        # Phase A: keys enforced, so per-key usage is recorded; the engine restarts for the capture.
        env_a = {k: v for k, v in env.items() if k != "YUNSHU_AUTH_DISABLED"}
        pa = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "yunshu_cli",
                "serve",
                model,
                "--port",
                str(ENGINE),
                "--no-console",
            ],
            env=_hermetic.server_env(declared=env_a),
            cwd=ROOT,
            start_new_session=True,
        )
        procs.append(pa)
        wait_ready(pa)
        mid = json.load(
            urllib.request.urlopen(
                urllib.request.Request(
                    f"http://127.0.0.1:{ENGINE}/v1/models",
                    headers={"Authorization": f"Bearer {key}"},
                )
            )
        )["data"][0]["id"]
        for k, n in ((key, 8), (key2, 3), (key3, 4)):
            for i in range(n):
                chat(k, mid, PROMPTS[i % len(PROMPTS)], 120)
        time.sleep(
            32
        )  # quota.FLUSH_S: the next accounted request writes the usage file
        for k in (key, key2, key3):
            chat(k, mid, PROMPTS[0], 60)
        time.sleep(5)
        os.killpg(pa.pid, signal.SIGTERM)
        pa.wait(timeout=60)
        procs.remove(pa)
        eng = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "yunshu_cli",
                "serve",
                model,
                "--port",
                str(ENGINE),
                "--no-console",
            ],
            env=_hermetic.server_env(declared=env),
            cwd=ROOT,
            start_new_session=True,
        )
        procs.append(eng)
        wait_ready(eng)
        con = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "yunshu_console",
                "--engine",
                f"http://127.0.0.1:{ENGINE}",
                "--port",
                str(CONSOLE),
                "--static-dir",
                str(ROOT / "python/yunshu_gateway/console_static"),
                "--log-level",
                "warning",
            ],
            env=env,
            cwd=ROOT,
            start_new_session=True,
        )
        procs.append(con)
        time.sleep(5)
        mid = Path(model).name
        mid = json.load(
            urllib.request.urlopen(
                urllib.request.Request(
                    f"http://127.0.0.1:{ENGINE}/v1/models",
                    headers={"Authorization": f"Bearer {key}"},
                )
            )
        )["data"][0]["id"]
        print("model id", mid, flush=True)
        chat(key, mid, PROMPTS[0])  # cold
        for rnd in range(3):  # cached-prefix follow-ups, then bursts of concurrency
            with cf.ThreadPoolExecutor(4) as ex:
                toks = list(
                    ex.map(
                        lambda p: chat(key, mid, p),
                        PROMPTS[: 2 + 2 * rnd] if rnd else PROMPTS[1:3],
                    )
                )
            print("round", rnd, toks, flush=True)
        for p in PROMPTS:
            chat(key, mid, p)
        import threading

        stop = threading.Event()

        def load() -> None:
            i = 0
            while not stop.is_set():
                try:
                    chat(key, mid, PROMPTS[i % len(PROMPTS)], 160)
                except Exception:  # noqa: BLE001 - background load only
                    time.sleep(1)
                i += 1

        threads = [threading.Thread(target=load, daemon=True) for _ in range(2)]
        for t in threads:
            t.start()
        rc = subprocess.run(
            [
                sys.executable,
                "scripts/docs/console_shots.py",
                f"http://127.0.0.1:{CONSOLE}",
            ],
            env={**env, "PATH": os.environ["PATH"]},
            cwd=ROOT,
        ).returncode
        stop.set()
        return rc
    finally:
        for p in procs:
            with contextlib.suppress(OSError):
                os.killpg(p.pid, signal.SIGKILL)
            with contextlib.suppress(OSError, subprocess.TimeoutExpired):
                p.wait(timeout=5)
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
