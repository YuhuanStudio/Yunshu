"""The SSD caches that are configured, and a scan / GC report for each (``yunshu cache``, doctor, the diagnostics bundle)."""

from __future__ import annotations

from pathlib import Path

from yunshu_engine import paths, settings


def cache_targets() -> list[tuple[str, Path, int | None]]:
    """``(label, directory, cap in bytes)`` for each SSD cache that is configured."""
    out: list[tuple[str, Path, int | None]] = []
    apc = paths.apc_dir()
    if apc is not None:
        from .disk_budget import resolve_cap_gb

        gb = resolve_cap_gb(settings.get("YUNSHU_APC_DISK_GB"), apc)
        out.append(("apc", apc, int(gb * (1 << 30)) if gb and gb > 0 else None))
    text = settings.get("YUNSHU_SSD_CACHE_DIR")
    if text and settings.get_bool("YUNSHU_SSD_CACHE"):
        gb = settings.get("YUNSHU_SSD_CACHE_MAX_GB")
        out.append(
            ("kv-ssd", Path(text).expanduser(), int(gb * (1 << 30)) if gb else None)
        )
    return out


def scan_caches(apply: bool) -> list[dict]:
    from . import cache_gc, disk_budget

    rows = []
    stale_days = float(settings.get("YUNSHU_CACHE_STALE_DAYS"))
    for label, directory, cap in cache_targets():
        budget = disk_budget.DiskBudget(
            directory,
            cap_bytes=cap or 0,
            reserve_pct=float(settings.get("YUNSHU_CACHE_RESERVE_PCT")),
            reserve_min_bytes=int(
                float(settings.get("YUNSHU_CACHE_RESERVE_GB")) * 2**30
            ),
        )
        try:
            effective = budget.effective_cap() if directory.is_dir() else cap
        except OSError:
            effective = cap
        rep = cache_gc.scan(
            directory, max_bytes=effective, apply=apply, stale_days=stale_days
        )
        rows.append(
            {
                "cache": label,
                "dir": str(directory),
                "exists": directory.is_dir(),
                "files": rep.files,
                "valid_bytes": rep.bytes,
                "cap_bytes": cap,
                "effective_cap_bytes": effective,
                "namespaces": rep.namespaces,
                "stale_namespaces": rep.stale_namespaces,
                "problems": rep.by_reason(),
                "reclaimable_bytes": sum(f.bytes for f in rep.findings),
                "freed_bytes": rep.freed,
                "applied": apply,
            }
        )
    return rows
