"""Yunshu CLI — doctor: can this machine serve, and if not, what to do.

Every check returns a status (ok / warn / fail), what was found, and for
anything not ok, the fix. ``yunshu doctor`` exits 1 when a check fails, so it
also works as a pre-flight step in scripts. ``yunshu serve`` runs the model
checks (path, memory) itself before it starts.
"""

from __future__ import annotations

from dataclasses import asdict

import typer
from rich.console import Console
from rich.table import Table

from yunshu_engine import paths, settings

from .._output import emit, is_json
from .common import Check
from .models import check_model, check_models_dir, check_sampling, check_speculative
from .runtime import (
    check_api_features,
    check_code_execution,
    check_port,
    check_service,
    check_settings,
)
from .storage import (
    check_cache_integrity,
    check_disk_budget,
    check_downloads,
    check_local_api_storage,
    check_prefix_disk,
    check_prefix_tiers,
)
from .system import (
    check_extras,
    check_memory,
    check_mlx,
    check_platform,
    check_python,
    check_versions,
)

console = Console()


def run_checks(
    model: str | None, host: str, port: int, *, no_metal: bool = False
) -> list[Check]:
    checks = check_platform()
    checks.append(check_python())
    if any(c.status == "fail" for c in checks):
        return checks
    info: dict
    if no_metal:
        mlx_checks, info = (
            [
                Check(
                    "mlx",
                    "warn",
                    "Metal probe skipped",
                    "Run `yunshu doctor` for the Metal availability check.",
                )
            ],
            {},
        )
    else:
        mlx_checks, info = check_mlx()
    checks += mlx_checks
    checks.append(check_memory(info))
    checks += check_versions()
    checks += check_extras()
    checks += check_settings()
    checks += check_models_dir(paths.models_dir())
    checks += check_downloads(paths.models_dir())
    checks += check_disk_budget(paths.models_dir())
    checks += check_cache_integrity()
    checks += check_api_features(host)
    checks.append(check_code_execution())
    checks += check_local_api_storage()
    if model:
        checks += check_model(model, info, metadata_only=no_metal)
        checks += check_sampling(model)
        if not no_metal:
            checks += check_speculative(model)
    checks.append(check_port(host, port))
    checks.append(check_prefix_disk())
    tiers = check_prefix_tiers()
    if tiers is not None:
        checks.append(tiers)
    checks.append(check_service())
    return checks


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
