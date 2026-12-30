"""Decode speed of Inkling-2-Mini across engines on the same machine, one server at a time (gpuq only; ports 18990-18998).

    inkling2_engine_compare.py --engines ours,mlxserve-exact,mlxserve-default,omlx-oq4e [--tree DIR] [--reps 3] [--tokens 192]

Engines (mlx-serve 26.10.2 cannot load the official checkpoint: MISSING WEIGHT model.embed_tokens.weight; the `oq4e` variants load Inkling-2-Mini-oQ4e-mtp): `ours` the Yunshu server of --tree (default this checkout) on the official bf16-attention checkpoint; `mlxserve-exact` mlx-serve 26.10.2 on the
same official checkpoint with --no-decode-attn-quant (dense attention decode); `mlxserve-default` the same with its default (decode from int8 / NVFP4
attention side copies, lossy); `omlx-oq4e` oMLX on Inkling-2-Mini-oQ4e-mtp (8-bit attention). Each server runs under a scratch HOME; the client streams a
chat completion at temperature 0 and reports (completion tokens - 1) / (last chunk - first chunk) per request, medians per prompt. Different engines may
produce different reasoning text (their own sampling and template), so only the rate is compared, with the token count printed."""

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
import json
import os
import signal
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from yunshu_verify import paths as host  # noqa: E402

OFFICIAL = str(host.MODELS_PRIMARY / "thinkingmachines/Inkling-2-Mini")
OQ4E = str(host.MODELS_PRIMARY / "Inkling-2-Mini-oQ4e-mtp")
# 26.10.2 cannot load the official or the oQ4e checkpoint (MISSING WEIGHT model.embed_tokens.weight)
MLXSERVE = str(
    host.COMPETITORS / "mlxserve-bin/26.11.1/mlx-serve-macos-arm64/mlx-serve"
)
OMLX = str(host.TEST_ENVS / "omlx-latest/bin/omlx")
PY = host.PYTHON
SCRATCH = host.BUILD_ROOT / "engine-compare"
PORT = 18991
TEXTS = (
    "The quick brown fox jumps over the lazy dog. " * 40 + "What is 2+3?",
    "def fibonacci(n):\n    return n if n < 2 else fibonacci(n - 1) + fibonacci(n - 2)\n"
    * 25
    + "Explain this code.",
    "Rayleigh scattering makes the sky blue because shorter wavelengths scatter more strongly. "
    * 20
    + "Summarize.",
)


def launch(engine: str, tree: str, home: Path):
    base = {
        k: v
        for k, v in _hermetic.scrub()[0].items()
        if not k.startswith(("YUNSHU_", "MLX_SERVE_"))
        and k not in ("PYTHONPATH", "PYTHONHOME")
    }
    base.update({"HOME": str(home), "HF_HUB_OFFLINE": "1", "NO_PROXY": "127.0.0.1"})
    p = str(PORT)
    if engine in ("ours", "ours-oq4e"):
        env = dict(base, PYTHONPATH=f"{tree}/python:{tree}")
        return [
            PY,
            "-m",
            "yunshu_cli",
            "serve",
            "-m",
            OQ4E if engine == "ours-oq4e" else OFFICIAL,
            "--port",
            p,
        ], env
    if engine in (
        "mlxserve-exact",
        "mlxserve-default",
        "mlxserve-oq4e-exact",
        "mlxserve-oq4e-default",
    ):
        cmd = [
            MLXSERVE,
            "serve",
            "--model",
            OQ4E if "oq4e" in engine else OFFICIAL,
            "--host",
            "127.0.0.1",
            "--port",
            p,
            "--ctx-size",
            "16384",
        ]
        if engine.endswith("exact"):
            cmd.append("--no-decode-attn-quant")
        return cmd, base
    if engine == "omlx-oq4e":
        models = home / "omlx-models"
        models.mkdir(parents=True, exist_ok=True)
        link = models / Path(OQ4E).name
        if not link.exists():
            link.symlink_to(OQ4E)
        cmd = [
            OMLX,
            "serve",
            "--model-dir",
            str(models),
            "--host",
            "127.0.0.1",
            "--port",
            p,
            "--no-hf-cache",
            "--base-path",
            str(home / "omlx-base"),
            "--log-level",
            "info",
        ]
        return cmd, base
    raise SystemExit(f"unknown engine {engine}")


def get(path: str, timeout: float = 5.0):
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}{path}", timeout=timeout) as r:
        return json.loads(r.read())


def model_id(engine: str) -> str:
    try:
        data = get("/v1/models")["data"]
        ids = [m["id"] for m in data]
        if engine == "omlx-oq4e":
            return next(i for i in ids if "oQ4e" in i)
        return ids[0]
    except Exception:
        return "inkling-2-mini"


def one_request(model: str, text: str, tokens: int):
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": text}],
            "max_tokens": tokens,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        body,
        {"Content-Type": "application/json"},
    )
    first = last = None
    chunks = 0
    usage = None
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            obj = json.loads(line[5:])
            if obj.get("usage"):
                usage = obj["usage"].get("completion_tokens")
            for ch in obj.get("choices") or []:
                d = ch.get("delta") or {}
                if d.get("content") or d.get("reasoning_content") or d.get("reasoning"):
                    now = time.perf_counter()
                    first = first or now
                    last = now
                    chunks += 1
    n = usage or chunks
    if first is None or last is None or last == first:
        return None
    return (n - 1) / (last - first), n


REQUIRED_VERSION = {
    "mlxserve": "26.11.1"
}  # the competitor build each arm must run; a different build refuses the arm


def check_binary(engine: str, cmd: list, tree: str) -> bool:
    """Print the binary an arm will run and its version / tree head; False (the arm is skipped, the run exits 1) when it is not the required one."""
    exe = cmd[0]
    if engine.startswith("mlxserve"):
        out = subprocess.run(
            [exe, "--version"], capture_output=True, text=True, timeout=60
        )
        # the version is the line that names the program; the binary also prints a "[mem]" line on stderr after it
        lines = (out.stdout + out.stderr).strip().splitlines()
        text = next((ln for ln in lines if ln.startswith("mlx-serve ")), "")
        want = REQUIRED_VERSION["mlxserve"]
        ok = want in text and want in exe
        print(
            f"BINARY {engine}: {exe} --version -> {text!r}; required {want}: {'ok' if ok else 'MISMATCH, arm refused'}",
            flush=True,
        )
        return ok
    if engine.startswith("ours"):
        head = subprocess.run(
            ["git", "-C", tree, "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "-C", tree, "status", "--porcelain", "--untracked-files=no"],
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
        print(
            f"BINARY {engine}: {exe} tree {tree} head {head}{' (uncommitted changes)' if dirty else ''}",
            flush=True,
        )
        return bool(head)
    print(f"BINARY {engine}: {exe}", flush=True)
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--engines", default="ours,mlxserve-exact,mlxserve-default,omlx-oq4e"
    )
    ap.add_argument("--tree", default=str(Path(__file__).resolve().parents[2]))
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--tokens", type=int, default=192)
    a = ap.parse_args()
    failed = 0
    for engine in a.engines.split(","):
        home = SCRATCH / engine
        home.mkdir(parents=True, exist_ok=True)
        cmd, env = launch(engine, a.tree, home)
        if not check_binary(engine, cmd, a.tree):
            failed += 1
            continue
        log = open(home / "server.log", "w")
        proc = subprocess.Popen(
            cmd,
            env=_hermetic.server_env(declared=env),
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        print(f"ENGINE {engine}: pid {proc.pid} {' '.join(cmd[:6])}", flush=True)
        try:
            deadline = time.time() + 900
            while time.time() < deadline:
                if proc.poll() is not None:
                    print(
                        f"ENGINE {engine}: server exited rc {proc.returncode}; see {home}/server.log",
                        flush=True,
                    )
                    break
                try:
                    get("/v1/models")
                    break
                except Exception:
                    time.sleep(3)
            else:
                print(f"ENGINE {engine}: not ready in 900 s", flush=True)
            if proc.poll() is not None:
                continue
            model = model_id(engine)
            one_request(model, TEXTS[0], 32)  # warm
            for n, text in enumerate(TEXTS):
                rates = []
                counts = []
                for _ in range(a.reps):
                    got = one_request(model, text, a.tokens)
                    if got:
                        rates.append(got[0])
                        counts.append(got[1])
                med = statistics.median(rates) if rates else float("nan")
                print(
                    f"RESULT {engine} prompt {n}: {med:.1f} tok/s decode (reps {[round(r, 1) for r in rates]}, tokens {counts})",
                    flush=True,
                )
        finally:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=30)
            except Exception:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except Exception:
                    pass
            log.close()
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
