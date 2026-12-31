"""Yunshu CLI — status subcommand.

Quick server health check and stats overview.
"""

from __future__ import annotations

import logging

import typer
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from yunshu_engine.settings import mask_url_userinfo

console = Console()
# No `no_args_is_help` — status has a single invoke_without_command callback, so bare
# `yunshu status` must RUN it (show status), not print the help screen.
status_app = typer.Typer(help="Server status.")

logger = logging.getLogger(__name__)


@status_app.callback(invoke_without_command=True)
def status(
    url: str = typer.Option(
        "http://localhost:8000",
        "--url",
        "-u",
        envvar="YUNSHU_GATEWAY_URL",
        help="Server URL.",
    ),
):
    """Show Yunshu server status."""
    from ._client import Gateway, GatewayError, unreachable
    from ._output import emit, is_json

    gw = Gateway(url)

    try:
        body = gw.health()
    except GatewayError:
        unreachable(url)

    data: dict = {}
    refused = None  # why the details are missing
    try:
        data = gw.get("/v1/yunshu/status", timeout=5)
    except GatewayError as exc:
        logger.debug("failed to fetch status", exc_info=True)
        refused = (
            exc.detail
            if exc.status == 401
            else f"this key may not read the server's state ({exc.status})"
            if exc.status == 403
            else str(exc)
        )

    listed = []
    try:
        listed = gw.models()
    except GatewayError:
        logger.debug("failed to fetch models", exc_info=True)
    rows = data.get("models") or []

    pause = data.get("serving_paused") or (
        {} if (body or {}).get("serving") == "paused" else None
    )
    healthy = (
        body is not None and pause is None
    )  # a paused server refuses every request

    if is_json():
        emit(
            {
                "healthy": healthy,
                "url": mask_url_userinfo(url),
                "serving_paused": pause,
                "details_error": refused,
                "status": data,
                "models": [m.get("id") for m in listed],
            }
        )
        return

    if pause is not None:
        color, state = "yellow", "Paused: every inference request is refused"
    elif body is not None and refused:
        color, state = "yellow", "Answering, but its state could not be read"
    elif body is not None:
        color, state = "green", "Healthy"
    else:
        color, state = "red", "Unhealthy"
    lines = [f"Status: [{color}]{state}[/]"]
    if pause:
        lines.append(
            f"Pause: {escape(str(pause.get('reason', '')))}"
            + (
                f" (retry after {pause['retry_after_s']}s)"
                if pause.get("retry_after_s")
                else ""
            )
        )
    lines.append(f"URL: {escape(mask_url_userinfo(url))}")
    if refused:
        lines.append(f"[red]Details unavailable:[/] {escape(refused)}")
    for d in data.get("drafter_alarms") or []:
        lines.append(
            f"[yellow]Drafter:[/] {escape(str(d.get('model')))} ({d.get('mode')}) accepted "
            f"{d.get('acceptance', 0):.0%} of drafts, usually {d.get('baseline', 0):.0%}: slower than it was"
        )
    if data.get("load_error"):
        lines.append(f"[red]Load error:[/] {escape(str(data['load_error']))}")
    memory = data.get("memory") or {}
    if memory.get("active_bytes") is not None:
        lines.append(
            f"GPU memory: {_fmt(memory['active_bytes'])} / {_fmt(memory.get('total_bytes') or 0)}"
        )
    reqs = data.get("requests")
    if reqs:
        lines.append(
            f"Requests: {reqs.get('active', 0)} active, {reqs.get('queued', 0)} queued"
            + (f", {reqs['waiting']} waiting" if reqs.get("waiting") else "")
        )

    console.print(
        Panel("\n".join(lines), title="[bold]Yunshu Server[/]", border_style=color)
    )

    shown = rows or listed
    if shown:
        table = Table(title="Models")
        table.add_column("ID", style="cyan")
        table.add_column("Status", justify="center")
        for m in shown:
            # a status row says it itself; a /v1/models entry keeps it under ``yunshu``
            loaded = m.get("loaded", (m.get("yunshu") or {}).get("loaded"))
            table.add_row(
                escape(str(m.get("id", "unknown"))),
                "[dim]Unknown[/]"
                if loaded is None
                else "[green]Loaded[/]"
                if loaded
                else "[dim]Registered[/]",
            )
        console.print(table)


def _fmt(b: int) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if b < 1024:
            return f"{b:.1f} {unit}"
        b /= 1024
    return f"{b:.1f} PB"
