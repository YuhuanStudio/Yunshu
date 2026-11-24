"""Yunshu CLI — doctor: can this machine serve, and if not, what to do.

Every check returns a status (ok / warn / fail), what was found, and for
anything not ok, the fix. ``yunshu doctor`` exits 1 when a check fails, so it
also works as a pre-flight step in scripts. ``yunshu serve`` runs the model
checks (path, memory) itself before it starts. The checks live in
``yunshu_gateway.diagnostics``; this module renders them.
"""

from __future__ import annotations

from dataclasses import asdict

import typer
from rich.console import Console
from rich.table import Table

from yunshu_engine import settings
from yunshu_gateway.diagnostics import (
    check_model,
    check_port,
    check_sampling,
    check_speculative,
    run_checks,
)

from .._output import emit, is_json

__all__ = [
    "check_model",
    "check_port",
    "check_sampling",
    "check_speculative",
    "doctor",
    "run_checks",
]

console = Console()


_MARK = {"ok": "[green]✓[/]", "warn": "[yellow]![/]", "fail": "[red]✗[/]"}


def doctor(
    model: str | None = typer.Option(
        None,
        "--model",
        "-m",
        help="Also check this model (path or repo id). Default: YUNSHU_MODEL.",
    ),
    host: str = typer.Option("127.0.0.1", "--host", help="Host you will serve on."),
    port: int = typer.Option(8000, "--port", "-p", help="Port you will serve on."),
    no_metal: bool = typer.Option(
        False, "--no-metal", help="Skip importing MLX; inspect CPU configuration only."
    ),
):
    """Check that this Mac can run Yunshu, and say how to fix what cannot."""
    checks = run_checks(
        model or settings.get("YUNSHU_MODEL"), host, port, no_metal=no_metal
    )
    failed = any(c.status == "fail" for c in checks)
    from yunshu_engine.version import yunshu_version

    if is_json():
        emit(
            {
                "version": yunshu_version(),
                "ok": not failed,
                "checks": [asdict(c) for c in checks],
            }
        )
    else:
        table = Table(title=f"Yunshu {yunshu_version()} — doctor", show_lines=False)
        table.add_column("", width=1)
        table.add_column("Check", style="bold")
        table.add_column("Found")
        table.add_column("Fix", style="cyan")
        for c in checks:
            table.add_row(_MARK[c.status], c.name, c.detail, c.fix)
        console.print(table)
        if failed:
            console.print("[red]Some checks failed — fix those before serving.[/]")
        else:
            console.print("[green]Ready to serve.[/]")
    if failed:
        raise typer.Exit(1)
