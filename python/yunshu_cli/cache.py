"""Yunshu CLI — cache: check and clean the SSD prefix caches.

``yunshu cache status`` reports what is on disk; ``yunshu cache gc`` removes stale namespaces (unused for YUNSHU_CACHE_STALE_DAYS, or whose checkpoint is gone), truncated /
corrupt / old-format entries and orphaned temp files, and trims each cache to its size cap.
``gc`` is a dry run until ``--apply``.
"""

from __future__ import annotations

import typer
from rich.console import Console

from yunshu_engine.apc.cache_report import scan_caches

from ._output import emit

console = Console()
cache_app = typer.Typer(
    help="Check and clean the SSD prefix caches.", no_args_is_help=True
)


def _gib(n: int) -> str:
    return f"{n / (1 << 30):.2f} GiB"


@cache_app.command("status")
def status():
    """Size, cap and problems of each SSD cache (changes nothing)."""
    rows = scan_caches(apply=False)

    def human():
        if not rows:
            console.print("No SSD cache is enabled.")
        for r in rows:
            cap = _gib(r["cap_bytes"]) if r["cap_bytes"] else "uncapped"
            console.print(
                f"[bold]{r['cache']}[/] {r['dir']}: {r['files']} files, "
                f"{_gib(r['valid_bytes'])} (cap {cap})"
            )
            days = r.get("written_bytes_by_day") or {}
            if days:
                day = max(days)
                mean = sum(days.values()) // len(days)
                console.print(
                    f"    written to the drive: {_gib(days[day])} on {day}, "
                    f"{_gib(mean)} per active day over {len(days)} day(s)"
                )
            for ns, n in sorted(r["namespaces"].items(), key=lambda kv: -kv[1]):
                tag = " [stale]" if ns in r["stale_namespaces"] else ""
                console.print(f"    {ns}: {_gib(n)}{tag}")
            if r["problems"]:
                console.print(
                    f"  [yellow]{r['problems']}[/] — {_gib(r['reclaimable_bytes'])} "
                    "reclaimable: `yunshu cache gc --apply`"
                )

    emit({"caches": rows}, human=human)


@cache_app.command("gc")
def gc(
    apply: bool = typer.Option(
        False, "--apply", help="Delete what is found (default: report only)."
    ),
):
    """Remove truncated, corrupt and old-format entries and orphaned temp files; enforce the cap.

    Safe while the server runs (a missing entry is a cache miss), but the cap trim is
    cleanest with the server stopped.
    """
    rows = scan_caches(apply=apply)

    def human():
        if not rows:
            console.print("No SSD cache is enabled.")
        for r in rows:
            verb = "freed" if apply else "would free"
            n = _gib(r["freed_bytes"] if apply else r["reclaimable_bytes"])
            console.print(
                f"[bold]{r['cache']}[/] {r['dir']}: {r['problems'] or 'clean'} — "
                f"{verb} {n}"
            )
        if rows and not apply and any(r["problems"] for r in rows):
            console.print("Run with --apply to delete.")

    emit({"caches": rows, "applied": apply}, human=human)
