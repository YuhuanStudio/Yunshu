"""Server launch helpers shared by the verify tool and the standalone scripts: stdlib only, so a script can import it
without the verify tool's own dependencies. ``target.Server`` adds the session-specific parts (token, effective-settings
check, port-owner check) on top of ``wait_ready``."""

from __future__ import annotations

import json
import socket
import subprocess
import time
import urllib.error
import urllib.request

POLL_S = 1.0  # readiness poll interval, seconds
PORTS = range(
    18990, 18997
)  # the range reserved for verification servers (sweeps look here for orphans)


class ServerNotReadyError(RuntimeError):
    """The server exited, or did not answer ready within the budget."""


def answers(port: int) -> bool:
    """Whether somebody listens on ``port`` of this machine. A bind to 127.0.0.1 succeeds beside a program that listens on
    every address, and its requests then go to that program."""
    with socket.socket() as s:
        s.settimeout(1.0)
        return s.connect_ex(("127.0.0.1", port)) == 0


def free_port(skip: frozenset[int] = frozenset()) -> int:
    for p in PORTS:
        if p in skip or answers(p):
            continue
        with socket.socket() as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                continue
    raise RuntimeError(f"no free port in {PORTS.start}-{PORTS.stop - 1}")


def http_get(
    url: str, timeout: float = 3.0, headers: dict | None = None
) -> tuple[int, bytes]:
    """(status, body) of one GET; a connection error raises, an HTTP error status is returned."""
    req = urllib.request.Request(url, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - local server
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def wait_until(
    check,
    proc: subprocess.Popen | None = None,
    timeout: float = 150.0,
    poll: float = POLL_S,
    what: str = "server",
) -> float:
    """Seconds until ``check()`` is true (an exception counts as false). Raises ServerNotReadyError when ``proc`` exits first
    or the budget runs out."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if proc is not None and proc.poll() is not None:
            raise ServerNotReadyError(
                f"{what} exited rc={proc.returncode} during startup"
            )
        try:
            if check():
                return time.monotonic() - t0
        except Exception:  # noqa: BLE001 - a probe that cannot connect yet is "not ready"
            pass
        time.sleep(poll)
    raise ServerNotReadyError(f"{what} not ready after {timeout:.0f}s")


def _ready_check(url: str):
    def check() -> bool:
        status, body = http_get(url, timeout=3, headers={"X-Yunshu-Internal": "1"})
        if status != 200:
            return False
        try:
            return bool(json.loads(body).get("ready", True))
        except (ValueError, AttributeError):
            return True

    return check


def wait_ready(
    base: str,
    proc: subprocess.Popen | None = None,
    timeout: float = 150.0,
    path: str = "/health/ready",
    poll: float = POLL_S,
) -> float:
    """Seconds until ``base + path`` answers 200 (a JSON body must also say ``ready``)."""
    return wait_until(_ready_check(base + path), proc, timeout, poll, what=base)
