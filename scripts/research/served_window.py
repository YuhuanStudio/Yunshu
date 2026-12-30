"""The engine's own per-step GPU busy / idle / host-segment evidence for a served decode, under the metalrt interposer.

    python scripts/research/served_window.py MODEL --out OUT.json [--draft off|default] [--port 18995] [--tree DIR]

A server starts with DYLD_INSERT_LIBRARIES=libmetalrt_trace2.dylib (gpu_window.py measures rounds 40-80 of a request and logs
"GPU window", "GPU idle by host segment" and "Host time by segment"), three 256-token requests run, and those log lines are
returned. The interposer perturbs timing slightly: these are attribution numbers, not speed numbers. Fails closed when no window line is logged.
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
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

KEEP = re.compile(
    r"SERVED_WINDOW|GPU window|GPU idle by host segment|Host time by segment|GPU per-kernel|round driver idle|Round driver layer"
)


def window_lines(text: str) -> list[str]:
    return [ln.strip() for ln in text.splitlines() if KEEP.search(ln)]


def free_port(preferred: int) -> int:
    """First port in 18990-18998 nothing listens on, starting at ``preferred`` (another worker may hold one)."""
    import socket

    for port in [*range(preferred, 18999), *range(18990, preferred)]:
        with socket.socket() as sk:
            if sk.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise RuntimeError("no free port in 18990-18998")


def serve_with_capture() -> None:
    """Server entry: gpu_window.tick(capture_kernels=False) in the decode step becomes True, so the one round at the window start is
    captured and its kernels named (the replay mutates live buffers: this server's output after that point is meaningless)."""
    _hermetic.scrub(in_place=True)
    from yunshu_engine import gpu_window

    pin = int(os.environ.get("CAPTURE_PIN_NODES") or 0)
    if pin:  # the DFlash lane's width budget pinned: the captured round has exactly this many drafts
        from yunshu_engine import spec_schedule

        spec_schedule.NodeBudget.choose = lambda self, room, ctx=None: min(
            self.size, pin, max(0, room)
        )
    original = gpu_window.tick
    calls = [0]

    def tick(**_kw):
        calls[0] += 1
        if calls[0] in (1, 39, 40, 41):
            print(
                f"SERVED_WINDOW tick call {calls[0]} state n={gpu_window._STATE['n']}",
                flush=True,
            )
        try:
            original(capture_kernels=True)
        except Exception as exc:  # noqa: BLE001
            print(f"SERVED_WINDOW tick failed: {type(exc).__name__}: {exc}", flush=True)
            raise

    gpu_window.tick = tick
    from yunshu_cli import main as cli

    sys.argv = [sys.argv[0], *sys.argv[2:]]
    cli()


def main() -> int:
    if sys.argv[1:2] == ["--serve-capture"]:
        serve_with_capture()
        return 0
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--capture",
        action="store_true",
        help="also name the kernels of one captured round (gpu_window per-kernel line)",
    )
    ap.add_argument("model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--draft", choices=("off", "default"), default="off")
    ap.add_argument(
        "--drafter",
        help="a DFlash drafter directory: serve with YUNSHU_DRAFT set to it",
    )
    ap.add_argument(
        "--pin-nodes",
        type=int,
        default=0,
        help="pin the DFlash width budget (with --capture)",
    )
    ap.add_argument("--port", type=int, default=18995)
    ap.add_argument("--tree")
    ap.add_argument(
        "--serial-steps",
        action="store_true",
        help="send min_tokens = max_tokens so the row takes the serial (non-pipelined) step: the per-kernel capture needs a step that "
        "ticks the window; the forward's kernels are the pipelined step's",
    )
    a = ap.parse_args()
    if not 18990 <= a.port <= 18998:
        print("port must be 18990-18998", file=sys.stderr)
        return 2
    a.port = free_port(a.port)
    here = Path(__file__).resolve()
    sys.path.insert(0, str(here.parent))
    sys.path.insert(0, str(here.parents[2] / "python"))
    from speed_vs_stock import N_TOKENS, make_prompt

    from yunshu_verify import paths as host

    tree = str(Path(a.tree or here.parents[2]).resolve())
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    log_path = out.with_suffix(".server.log")
    env = dict(
        _hermetic.scrub()[0],
        PYTHONPATH=os.path.join(tree, "python"),
        DYLD_INSERT_LIBRARIES=str(host.METALRT / "libmetalrt_trace2.dylib"),
        YUNSHU_AUTH_DISABLED="1",
        YUNSHU_APC_DISK="0",
        YUNSHU_HOST="127.0.0.1",
        YUNSHU_CONSOLE="0",
    )
    if a.draft == "off":
        env["YUNSHU_DRAFT"] = "off"
    elif a.drafter:
        env["YUNSHU_DRAFT"] = a.drafter
    if a.pin_nodes:
        env["CAPTURE_PIN_NODES"] = str(a.pin_nodes)
    log = open(log_path, "w")  # noqa: SIM115
    proc = subprocess.Popen(
        [
            sys.executable,
            *([str(here), "--serve-capture"] if a.capture else ["-m", "yunshu_cli"]),
            "serve",
            "--model",
            a.model,
            "--port",
            str(a.port),
            "--no-console",
        ],
        cwd=tree,
        env=_hermetic.server_env(declared=env),
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    url = f"http://127.0.0.1:{a.port}"
    try:
        for _ in range(1800):
            try:
                urllib.request.urlopen(url + "/v1/models", timeout=2)
                break
            except Exception:  # noqa: BLE001
                if proc.poll() is not None:
                    raise RuntimeError(
                        f"server exited rc={proc.returncode}: {log_path.read_text()[-500:]}"
                    ) from None
                time.sleep(1)
        else:
            raise RuntimeError("server not ready")
        for i in range(4):
            body = {
                "model": "default",
                "messages": make_prompt(i),
                "max_tokens": N_TOKENS,
                "temperature": 0,
            }
            if a.serial_steps:
                body["min_tokens"] = N_TOKENS
            req = urllib.request.Request(
                url + "/v1/chat/completions",
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=900) as r:
                r.read()
    finally:
        with contextlib.suppress(Exception):
            os.killpg(proc.pid, 9)
        proc.wait(30)
        log.close()
    lines = window_lines(log_path.read_text(errors="replace"))
    if not any("GPU window (" in ln for ln in lines):
        print(
            "no GPU window line: interposer not loaded or no steady window",
            file=sys.stderr,
        )
        return 1
    out.write_text(
        json.dumps(
            {"model": a.model, "draft": a.draft, "tree": tree, "lines": lines}, indent=1
        )
    )
    print(
        "\n".join(
            ln[:600]
            for ln in lines
            if "GPU window (" in ln or "idle by host" in ln or "Host time" in ln
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
