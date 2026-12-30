"""GPUQ-only: MLX peak memory of one server after load and after prompts of growing length (ports 18990-18999).

    mlxmain_load_peak.py --tree DIR --python PY --model DIR --log FILE [--port 18991] [--words 1500,12000]

The peak comes from the server log ("... peak N MiB") that the round driver prints after a checkpoint flush. The server is
always killed with SIGKILL on exit. Exit 1 when no peak line was seen."""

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
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

PEAK = re.compile(r"peak (\d+) MiB")
FOOT = re.compile(r"Footprint: ([\d.]+) (KB|MB|GB)")


def footprint_gib(text: str) -> float | None:
    m = FOOT.search(text)
    if not m:
        return None
    return float(m.group(1)) * {"KB": 2**-20, "MB": 2**-10, "GB": 1.0}[m.group(2)]


class Sampler(threading.Thread):
    """Max physical footprint of one pid (the `footprint` tool), sampled until stopped."""

    def __init__(self, pid: int):
        super().__init__(daemon=True)
        self.pid, self.max, self.stop_ev = pid, 0.0, threading.Event()

    def run(self) -> None:
        while not self.stop_ev.is_set():
            try:
                out = subprocess.run(
                    ["footprint", "-p", str(self.pid)],
                    capture_output=True,
                    text=True,
                    timeout=30,
                ).stdout
                v = footprint_gib(out)
                if v:
                    self.max = max(self.max, v)
            except Exception:
                pass
            self.stop_ev.wait(0.5)


def peaks(text: str) -> list[int]:
    return [int(x) for x in PEAK.findall(text)]


def call(url: str, body: dict | None = None, timeout: float = 900) -> dict:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(
        url, data=data, headers={"content-type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tree", type=Path, required=True)
    p.add_argument("--python", required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--log", type=Path, required=True)
    p.add_argument("--port", type=int, default=18991)
    p.add_argument("--words", default="300,1500,4000,12000")
    p.add_argument("--set", action="append", default=[])
    p.add_argument(
        "--pypath-first",
        default="",
        help="directory put first on PYTHONPATH (a sitecustomize hook)",
    )
    a = p.parse_args(argv)
    if not 18990 <= a.port <= 18999:
        raise SystemExit("port must be in 18990-18999")
    env = dict(
        _hermetic.scrub()[0],
        PYTHONPATH=":".join(
            x for x in (a.pypath_first, f"{a.tree / 'python'}", f"{a.tree}") if x
        ),
        PYTHONDONTWRITEBYTECODE="1",
    )
    cmd = [
        a.python,
        "-m",
        "yunshu_cli",
        "serve",
        "-m",
        str(a.model),
        "--host",
        "127.0.0.1",
        "--port",
        str(a.port),
    ]
    for s in a.set:
        cmd += ["--set", s]
    a.log.parent.mkdir(parents=True, exist_ok=True)
    with a.log.open("wb") as lf:
        proc = subprocess.Popen(
            cmd,
            stdout=lf,
            stderr=subprocess.STDOUT,
            env=_hermetic.server_env(declared=env),
            start_new_session=True,
        )
    base = f"http://127.0.0.1:{a.port}"
    seen = False
    sampler = Sampler(proc.pid)
    sampler.start()
    try:
        t0 = time.time()
        while True:
            if proc.poll() is not None:
                print("server exited", proc.returncode, flush=True)
                return 1
            try:
                call(base + "/health/ready", timeout=5)
                break
            except Exception:
                if time.time() - t0 > 900:
                    print("server not ready in 900 s", flush=True)
                    return 1
                time.sleep(3)
        model = call(base + "/v1/models")["data"][0]["id"]
        mem = lambda: (call(base + "/v1/yunshu/status") or {}).get("memory")  # noqa: E731
        print(
            json.dumps(
                {
                    "stage": "ready",
                    "foot_max_gib": round(sampler.max, 2),
                    "mem": mem(),
                    "peaks": peaks(a.log.read_text(errors="replace")),
                }
            ),
            flush=True,
        )
        for n in [int(x) for x in a.words.split(",")]:
            text = " ".join(f"w{i % 997}" for i in range(n))
            r = call(
                base + "/v1/chat/completions",
                {
                    "model": model,
                    "messages": [{"role": "user", "content": f"[{n}] {text}\nSay hi."}],
                    "max_tokens": 4,
                    "temperature": 0,
                },
            )
            time.sleep(2)
            pk = peaks(a.log.read_text(errors="replace"))
            seen = seen or bool(pk)
            print(
                json.dumps(
                    {
                        "stage": f"words{n}",
                        "prompt_tokens": (r.get("usage") or {}).get("prompt_tokens"),
                        "foot_max_gib": round(sampler.max, 2),
                        "mem": mem(),
                        "peaks": pk[-6:],
                    }
                ),
                flush=True,
            )
    finally:
        sampler.stop_ev.set()
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    return 0 if seen else 1


if __name__ == "__main__":
    sys.exit(main())
