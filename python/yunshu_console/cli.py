"""Command line of the console process, without typer or rich (they alone cost ~25 MiB of RSS).

``python -m yunshu_console`` is what ``yunshu serve`` (sibling) and the launchd job run;
``yunshu console`` is the same thing with the CLI's help formatting.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import math
import os
import signal
import socket
import subprocess
import sys
import time
from typing import Any

DEFAULT_ENGINE = "http://127.0.0.1:8000"


def port_busy(host: str, port: int) -> bool:
    """True when something already listens there (e.g. the service's console job)."""
    probe = "127.0.0.1" if host in ("0.0.0.0", "") else host
    try:
        with socket.create_connection((probe, port), timeout=0.4):
            return True
    except OSError:
        return False


def _seconds(etime: str) -> int:
    days, _, clock = etime.rpartition("-")
    total = 0
    for part in clock.split(":"):
        total = total * 60 + int(part)
    return total + 86400 * int(days or 0)


def young_processes(table: str, younger_than: int = 120) -> list[str]:
    """Lines of ``ps -axo pid=,ppid=,etime=,comm=`` for processes that just started, with their parent's name.
    Program names only: arguments and environments can hold keys."""
    rows: dict[str, tuple[str, str, str]] = {}
    for line in table.splitlines():
        parts = line.split(None, 3)
        if len(parts) == 4:
            rows[parts[0]] = (parts[1], parts[2], parts[3].rsplit("/", 1)[-1])
    out = []
    # youngest first: the one that sent the signal has most likely just started
    for pid, (ppid, etime, name) in sorted(
        rows.items(), key=lambda r: _seconds(r[1][1])
    ):
        if _seconds(etime) < younger_than and name not in ("ps", "mdworker_shared"):
            parent = rows.get(ppid, ("", "", "?"))[2]
            out.append(f"{pid} {name} (parent {ppid} {parent}, {etime})")
    return out[:20]


def shutdown_note(sig: int) -> str:
    try:
        table = subprocess.run(
            ["/bin/ps", "-axo", "pid=,ppid=,etime=,comm="],
            capture_output=True,
            text=True,
            timeout=3,
        ).stdout
        young = "; ".join(young_processes(table)) or "none"
    except (OSError, subprocess.SubprocessError, ValueError):
        young = "unknown"
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    return (
        f"{stamp} console pid {os.getpid()} got {signal.Signals(sig).name} "
        f"(parent {os.getppid()}); processes under 2 min old: {young}"
    )


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="yunshu console",
        description="The console process: the web console and docs on one port, a reverse proxy "
        "to the engine API, and the recorded history that survives engine restarts.",
    )
    p.add_argument(
        "--engine",
        "-e",
        help=f"Engine URL to watch and proxy to (YUNSHU_CONSOLE_ENGINE, else {DEFAULT_ENGINE}), or `auto` to follow whichever local engine is running (YUNSHU_CONSOLE_DISCOVER_PORTS).",
    )
    p.add_argument(
        "--host",
        help="Bind host (default 127.0.0.1; 0.0.0.0 serves the local network too; YUNSHU_CONSOLE_HOST).",
    )
    p.add_argument(
        "--port", "-p", type=int, help="Bind port (default 8100; YUNSHU_CONSOLE_PORT)."
    )
    p.add_argument(
        "--https-port",
        type=int,
        help="Port of the same console over HTTPS, which browsers of other devices need for the microphone and the camera. "
        "Default: the next port, when the console listens beyond this Mac; 0 turns it off (YUNSHU_CONSOLE_HTTPS_PORT).",
    )
    p.add_argument(
        "--engine-token",
        help="Bearer token for reading the engine (YUNSHU_CONSOLE_ENGINE_TOKEN, else YUNSHU_AUTH_TOKEN).",
    )
    p.add_argument(
        "--config", "-c", help="TOML file of YUNSHU_* settings (the engine's)."
    )
    p.add_argument(
        "--no-history",
        action="store_true",
        help="Do not record the metrics history or request log.",
    )
    p.add_argument("--log-level", default="info", help="uvicorn log level.")
    p.add_argument(
        "--static-dir",
        help="Serve this console build instead of the packaged one (development, tests).",
    )
    return p


def https_port(asked: int | None, host: str, port: int) -> int | None:
    """The port of the HTTPS side, or None. A console only this Mac reaches needs none: localhost counts as secure."""
    from yunshu_engine import settings

    value = settings.get("YUNSHU_CONSOLE_HTTPS_PORT") if asked is None else asked
    if value is None:
        value = 0 if host in ("127.0.0.1", "localhost", "::1") else port + 1
    if not value:
        return None
    if port_busy(host, value):
        print(
            f"Warning: port {value} is taken: no HTTPS for other devices (YUNSHU_CONSOLE_HTTPS_PORT names another).",
            file=sys.stderr,
            flush=True,
        )
        return None
    return int(value)


def run(args: argparse.Namespace) -> None:
    import uvicorn

    from yunshu_common import signal_sender
    from yunshu_common.keys import KeyFileReader
    from yunshu_engine import paths, settings

    if args.config:
        settings.set_override(
            "YUNSHU_CONFIG", os.path.abspath(os.path.expanduser(args.config))
        )
    if args.engine:
        settings.set_override("YUNSHU_CONSOLE_ENGINE", args.engine)
    if args.engine_token:
        settings.set_override("YUNSHU_CONSOLE_ENGINE_TOKEN", args.engine_token)
    if args.no_history:
        settings.set_override("YUNSHU_CONSOLE_HISTORY", False)
    bind_host = args.host or settings.get("YUNSHU_CONSOLE_HOST") or "127.0.0.1"
    bind_port = int(args.port or settings.get("YUNSHU_CONSOLE_PORT") or 8100)
    from .app import build_from_settings

    app = build_from_settings(
        args.engine, static_dir=args.static_dir, bind_host=bind_host
    )
    app.state.poller.bind_host = bind_host
    shown = "127.0.0.1" if bind_host == "0.0.0.0" else bind_host
    print(
        f"Yunshu console http://{shown}:{bind_port}/console/  ->  engine {'auto (discovering)' if app.state.discovery else app.state.engine_url}",
        file=sys.stderr,
        flush=True,
    )
    from yunshu_gateway.local_operator import owner_rule

    print(owner_rule(), file=sys.stderr, flush=True)
    if bind_host not in ("127.0.0.1", "localhost", "::1") and not (
        settings.get("YUNSHU_AUTH_TOKEN") or KeyFileReader().has_keys()
    ):
        print(
            "Warning: no auth token and no API key: anyone on the network can read this console's history. "
            "Set YUNSHU_AUTH_TOKEN or create a key.",
            file=sys.stderr,
            flush=True,
        )
    # SIGTERM: open proxied streams get this long, then they are cancelled and the process exits
    # (uvicorn alone waits for them without limit, until launchd kills the job).
    drain = max(0, math.ceil(float(settings.get("YUNSHU_CONSOLE_DRAIN_TIMEOUT"))))

    class Beside(uvicorn.Server):
        """The HTTPS port: starts and ends with the first server, which alone hears signals."""

        renewal: asyncio.Task[None] | None = None

        def capture_signals(self) -> Any:
            return contextlib.nullcontext()

        async def startup(self, *a: Any, **kw: Any) -> None:
            await super().startup(*a, **kw)
            if self.started and self.config.ssl is not None:
                self.renewal = asyncio.create_task(
                    https.renew(self.config.ssl, paths.home())
                )

        async def serve(self, *a: Any, **kw: Any) -> None:
            try:
                await super().serve(*a, **kw)
            except (OSError, SystemExit) as exc:
                # Uvicorn exits on a bind failure. A port check cannot reserve the port,
                # and an optional listener must not take the HTTP server down with it.
                print(
                    f"Warning: no HTTPS for the console: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
            finally:
                if self.renewal is not None:
                    self.renewal.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await self.renewal
                app.state.https = None

    class Server(uvicorn.Server):
        beside: asyncio.Task[None] | None = None

        async def startup(self, *a: Any, **kw: Any) -> None:
            await super().startup(*a, **kw)
            if secure is not None and self.started:
                self.beside = asyncio.create_task(secure.serve())
            # after uvicorn's own handlers, which this one runs after it has written down the sender (B-605)
            signal_sender.watch(paths.home() / "signal-senders.log")

        def handle_exit(self, sig: int, frame: Any) -> None:
            if not self.should_exit:
                # macOS does not tell Python who sent a signal: say who is young enough to have (B-605)
                print(shutdown_note(sig), file=sys.stderr, flush=True)
            super().handle_exit(sig, frame)

        async def shutdown(self, *a: Any, **kw: Any) -> None:
            if secure is not None and self.beside is not None:
                secure.should_exit = True
                with contextlib.suppress(Exception, asyncio.CancelledError):
                    await self.beside
            await super().shutdown(*a, **kw)

    secure = None
    if tls_port := https_port(args.https_port, bind_host, bind_port):
        from . import https

        if made := https.prepare(paths.home()):
            cert, key, authority = made
            secure = Beside(
                uvicorn.Config(
                    app,
                    host=bind_host,
                    port=tls_port,
                    log_level=args.log_level,
                    lifespan="off",  # the first server's
                    timeout_graceful_shutdown=drain,
                    ssl_certfile=str(cert),
                    ssl_keyfile=str(key),
                )
            )
            app.state.https = {"port": tls_port, "authority": str(authority)}
            print(
                f"Yunshu console https://<this Mac>:{tls_port}/console/  (for other devices: microphone and camera)",
                file=sys.stderr,
                flush=True,
            )

    server = Server(
        uvicorn.Config(
            app,
            host=bind_host,
            port=bind_port,
            log_level=args.log_level,
            timeout_graceful_shutdown=drain,
        )
    )
    with contextlib.suppress(KeyboardInterrupt):
        server.run()
    if not server.started:
        sys.exit(3)  # as uvicorn.run does when it could not start


def main(argv: list[str] | None = None) -> None:
    run(parser().parse_args(argv))
