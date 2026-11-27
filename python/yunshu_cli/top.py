"""``yunshu top``: a live terminal dashboard for a running server (models, requests, throughput, memory, cache).

The TUI is ``rich.live`` plus a stdlib raw-keyboard reader, not Textual: rich is already imported by every CLI
command (``import rich.live`` adds under 1 ms to rich.console, measured; Textual is not installed here, would be a new
dependency and brings its own event loop and widget tree), and the screen is one text frame redrawn a few times a second, which needs none of
Textual's widgets. The frame itself is a pure function in ``top_view`` so it is tested without a terminal.
"""

from __future__ import annotations

import contextlib
import os
import select
import sys
import threading
from collections.abc import Iterator

import typer
from rich.console import Console, Group

from . import top_data
from ._client import Gateway, url_option
from ._output import emit, fail, is_json
from .top_view import ViewState, frame_text, render


def parse_keys(data: bytes) -> list[str]:
    """Bytes read from a terminal in cbreak mode as key names (``up``, ``down``, ``enter``, ``esc``, ``backspace``, ``ctrl-c`` or a character)."""
    keys: list[str] = []
    i = 0
    while i < len(data):
        b = data[i : i + 1]
        if b == b"\x1b":
            seq = data[i : i + 3]
            if seq in (b"\x1b[A", b"\x1bOA"):
                keys.append("up")
                i += 3
            elif seq in (b"\x1b[B", b"\x1bOB"):
                keys.append("down")
                i += 3
            elif data[i + 1 : i + 2] in (
                b"[",
                b"O",
            ):  # another escape sequence: skip it
                i += 2
                while i < len(data) and not 0x40 <= data[i] <= 0x7E:
                    i += 1
                i += 1
            else:
                keys.append("esc")
                i += 1
        elif b in (b"\r", b"\n"):
            keys.append("enter")
            i += 1
        elif b in (b"\x7f", b"\x08"):
            keys.append("backspace")
            i += 1
        elif b == b"\x03":
            keys.append("ctrl-c")
            i += 1
        else:
            n = 1
            while (
                i + n < len(data)
                and (data[i] & 0xC0) == 0xC0
                and (data[i + n] & 0xC0) == 0x80
            ):
                n += 1
            keys.append(data[i : i + n].decode("utf-8", "replace"))
            i += n
    return keys


@contextlib.contextmanager
def _cbreak(fd: int) -> Iterator[None]:
    import termios
    import tty

    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        yield
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def _live(gw: Gateway, interval: float, st: ViewState, console: Console) -> None:
    from rich.live import Live

    feed = top_data.Feed(gw)
    lock = threading.Lock()
    box: dict[str, top_data.Snapshot | None] = {"snap": None}
    stop = threading.Event()

    def poll_loop() -> None:
        while not stop.is_set():
            if not st.paused:
                snap = feed.poll()
                with lock:
                    box["snap"] = snap
            stop.wait(interval)

    threading.Thread(target=poll_loop, name="yunshu-top-poll", daemon=True).start()
    fd = sys.stdin.fileno()
    try:
        with (
            _cbreak(fd),
            Live(console=console, screen=True, auto_refresh=False) as live,
        ):
            while not st.quit:
                with lock:
                    snap = box["snap"]
                if snap is not None:
                    w, h = console.size
                    live.update(Group(*render(snap, st, w, h)), refresh=True)
                else:
                    live.update(
                        Group(
                            *render(
                                top_data.Snapshot(t=0.0, error="connecting"),
                                st,
                                *console.size,
                            )
                        ),
                        refresh=True,
                    )
                ready, _, _ = select.select([fd], [], [], 0.25)
                if ready:
                    for key in parse_keys(os.read(fd, 64)):
                        st.handle_key(key)
                    continue  # repaint at once after a key
    finally:
        stop.set()
        feed.close()


def top(
    url: str = url_option(),
    once: bool = typer.Option(
        False,
        "--once",
        help="Print one snapshot and exit (also when stdout is not a terminal).",
    ),
    interval: float = typer.Option(2.0, "--interval", min=0.5, help="Refresh seconds."),
    sort: str = typer.Option(
        "age", "--sort", help="Start sorted by: " + ", ".join(top_data.SORTS) + "."
    ),
    ascii_only: bool = typer.Option(
        False, "--ascii", help="Draw with ascii only (no block characters)."
    ),
    no_color: bool = typer.Option(
        False, "--no-color", help="No colour (NO_COLOR is also honoured)."
    ),
) -> None:
    """Live dashboard: models, requests in flight, tokens/s, memory, cache and speculative stats.

    Keys: q quit, s sort, r reverse, / filter, p pause, j/k select, enter detail, e errors, ? help.
    --once prints one frame; --json prints one machine-readable snapshot (for scripts). Both exit 2 when the
    server cannot be reached.
    """
    if sort not in top_data.SORTS:
        fail(f"--sort must be one of: {', '.join(top_data.SORTS)}", code=2)
    gw = Gateway(url)
    st = ViewState(sort=sort, ascii=ascii_only)
    console = Console(no_color=no_color or None, legacy_windows=False)
    live = sys.stdin.isatty() and sys.stdout.isatty() and not once and not is_json()
    if live:
        st.ascii = st.ascii or "utf" not in (console.encoding or "").lower()
        with contextlib.suppress(KeyboardInterrupt):
            _live(gw, interval, st, console)
        return
    feed = top_data.Feed(gw)
    try:
        snap = feed.poll()
    finally:
        feed.close()
    if snap.error is not None:
        low = snap.error.lower()
        hint = (
            " (set YUNSHU_AUTH_TOKEN for a token-gated server)"
            if any(w in low for w in ("auth", "token", "api key"))
            else " - start the server with `yunshu serve`"
        )
        fail(f"cannot read {url}: {snap.error}{hint}", code=2)
    if is_json():
        emit(top_data.to_json(snap))
        return
    st.ascii = st.ascii or "utf" not in (console.encoding or "").lower()
    width = console.width
    print(frame_text(snap, st, width=width, height=None))
