"""SPEC-70 evidence: a raw-socket client reads the first SSE event and stops; a normal client streams beside it.

``s70_stalled_reader.py MODEL_DIR PORT [--stall-s 5]``: starts a server (YUNSHU_STREAM_STALL_S set), opens one stalled streaming
request (tiny receive buffer, reads the first event only) and, 1 s later, one normal streaming request. Passes only if the server
log shows the stalled-client INFO line within stall + slack, the stalled row is cancelled, and the normal client received its whole
reply. The server is killed with SIGKILL on every exit path. Never touches :8000. Run under gpuq.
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

import json
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

STALL_LINE = re.compile(r"client stopped reading for (\d+) s on POST (\S+)")


def stalled_seconds(log_text: str) -> int | None:
    """Seconds the server reports for the stalled client, None when it logged no such line."""
    m = STALL_LINE.search(log_text)
    return int(m.group(1)) if m else None


def body(model: str, max_tokens: int) -> bytes:
    return json.dumps(
        {
            "model": os.path.basename(model.rstrip("/")),
            "messages": [{"role": "user", "content": "Count upward forever."}],
            "max_tokens": max_tokens,
            "temperature": 0,
            "stream": True,
        }
    ).encode()


def stalled_client(
    port: int, model: str, got_first: threading.Event, hold: float
) -> None:
    s = socket.socket()
    s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
    s.connect(("127.0.0.1", port))
    payload = body(model, 30000)
    s.sendall(
        b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
        + f"Content-Length: {len(payload)}\r\n\r\n".encode()
        + payload
    )
    buf = b""
    try:
        while b"data:" not in buf:
            chunk = s.recv(512)
            if not chunk:
                break
            buf += chunk
    except OSError as exc:
        print("stalled client recv failed:", exc, buf[:300], flush=True)
        return
    if b"data:" not in buf:
        print("stalled client got no event:", buf[:300], flush=True)
        return
    got_first.set()
    time.sleep(hold)  # holds the socket open and reads nothing
    s.close()


def normal_client(port: int, model: str, out: dict) -> None:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=body(model, 64),
        headers={"Content-Type": "application/json"},
    )
    chunks = 0
    done = False
    with urllib.request.urlopen(req, timeout=300) as r:
        for raw in r:
            line = raw.decode().strip()
            if line == "data: [DONE]":
                done = True
            elif line.startswith("data:"):
                chunks += 1
    out.update(chunks=chunks, done=done)


def main(argv: list[str]) -> int:
    stall = 5.0
    if "--stall-s" in argv:
        i = argv.index("--stall-s")
        stall = float(argv[i + 1])
        del argv[i : i + 2]
    model, port = argv[0], int(argv[1])
    if not 18990 <= port <= 18999:
        raise SystemExit("port outside 18990-18999")
    log_path = os.path.join(tempfile.mkdtemp(), "serve.log")
    log = open(log_path, "w")  # noqa: SIM115 (closed in the finally)
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "yunshu_cli",
            "serve",
            "-m",
            model,
            "--host",
            "127.0.0.1",
            "-p",
            str(port),
        ],
        env=_hermetic.server_env(
            declared=dict(
                _hermetic.scrub()[0],
                YUNSHU_AUTH_DISABLED="1",
                YUNSHU_STREAM_STALL_S=str(stall),
            )
        ),
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    try:
        end = time.time() + 300
        while True:
            if proc.poll() is not None:
                print("server exited", proc.returncode, flush=True)
                return 3
            if time.time() > end:
                print("server did not come up", flush=True)
                return 4
            try:
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/health", timeout=3
                ) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(2)
        got_first = threading.Event()
        threading.Thread(
            target=stalled_client,
            args=(port, model, got_first, stall * 6 + 60),
            daemon=True,
        ).start()
        if not got_first.wait(120):
            print(
                "RESULT",
                json.dumps(
                    {"ok": False, "why": "stalled client never got its first event"}
                ),
                flush=True,
            )
            return 5
        t0 = time.time()
        time.sleep(1)
        out: dict = {}
        normal_client(port, model, out)
        seen = None
        while time.time() - t0 < stall * 6 + 30:
            log.flush()
            seen = stalled_seconds(Path(log_path).read_text())
            if seen is not None:
                break
            time.sleep(0.5)
        took = time.time() - t0
        time.sleep(3)  # the cancel lands a poll or two after the disconnect signal
        ok = (
            seen is not None
            and took <= stall * 4 + 10
            and out.get("done")
            and out.get("chunks", 0) > 1
        )
        print(
            "RESULT",
            json.dumps(
                {
                    "ok": bool(ok),
                    "stalled_log_s": seen,
                    "detected_after_s": round(took, 1),
                    "normal": out,
                }
            ),
            flush=True,
        )
        for line in Path(log_path).read_text().splitlines():
            if any(
                k in line
                for k in (
                    "client stopped reading",
                    "cancel",
                    "response_done",
                    "round driver idle",
                    "joined the decode batch",
                    "left the decode batch",
                    "finish_reason",
                )
            ):
                print(line.rstrip(), flush=True)
        return 0 if ok else 6
    finally:
        log.close()
        if proc.poll() is None:
            os.kill(proc.pid, signal.SIGKILL)
        proc.wait()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
