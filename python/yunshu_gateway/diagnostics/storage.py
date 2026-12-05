"""Doctor checks of disks, caches and stored data."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from yunshu_engine import paths, settings

from .common import Check, _dir_bytes, _gib


def check_prefix_disk() -> Check:
    """The APC SSD tier: where it lives, what it holds, whether the disk can carry it."""
    d = paths.apc_dir()
    if d is None:
        return Check(
            "prefix cache disk",
            "ok",
            "off (YUNSHU_APC_DISK=0): evicted prefixes are re-prefilled",
        )
    from yunshu_engine.apc.disk_budget import resolve_cap_gb

    cap = resolve_cap_gb(settings.get("YUNSHU_APC_DISK_GB"), d)
    probe = d
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        free = shutil.disk_usage(probe).free / 1024**3
    except OSError as exc:
        return Check(
            "prefix cache disk",
            "warn",
            f"{d}: cannot read free space ({exc})",
            "Set YUNSHU_APC_DISK_DIR to a writable volume, or YUNSHU_APC_DISK=0.",
        )
    used = _dir_bytes(d) / 1024**3 if d.exists() else 0.0
    msg = f"{d} ({used:.1f} GiB used, cap {cap:.0f} GiB, {free:.0f} GiB free)"
    try:
        from yunshu_engine.apc import disk_budget

        per_ns: dict[str, int] = {}
        for e in disk_budget.scan_root(d):
            per_ns[e.ns] = per_ns.get(e.ns, 0) + e.size
        if len(per_ns) > 1:
            msg += "; namespaces: " + ", ".join(
                f"{k} {v / 1024**3:.1f}" for k, v in sorted(per_ns.items())
            )
    except Exception:
        pass
    if free < min(cap, 20.0):
        return Check(
            "prefix cache disk",
            "warn",
            msg,
            "Little free space: lower YUNSHU_APC_DISK_GB, point "
            "YUNSHU_APC_DISK_DIR at another volume, or set YUNSHU_APC_DISK=0.",
        )
    return Check("prefix cache disk", "ok", msg)


def check_prefix_tiers() -> Check | None:
    """The lower APC storage tiers (YUNSHU_APC_DISK_TIERS): mounted or not, free space, and
    the bandwidth measured at the last startup (never probed here)."""
    raw = settings.get("YUNSHU_APC_DISK_TIERS")
    if not raw or paths.apc_dir() is None:
        return None
    from yunshu_engine.apc_storage import (
        ProfileStore,
        device_name,
        mount_of,
        parse_tiers,
    )

    store = ProfileStore(paths.home() / "cache" / "apc-device-profiles.json")
    parts, warn = [], False
    for spec in parse_tiers(raw):
        probe = spec.path
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        mounted = spec.path.exists() or (
            not str(spec.path).startswith(("/Volumes/", "/mnt/", "/media/"))
        )
        if not mounted:
            parts.append(f"{spec.path} NOT MOUNTED (skipped until it is)")
            warn = True
            continue
        try:
            free = f"{shutil.disk_usage(probe).free / 1024**3:.0f} GiB free"
        except OSError:
            free, warn = "free space unreadable", True
        prof = store.get(str(mount_of(spec.path)), ttl_s=float("inf"))
        speed = (
            f", read {prof.read_bps / 1e6:.0f} MB/s, {prof.latency_s * 1e3:.1f} ms"
            if prof
            else ", not profiled yet (measured at the next start)"
        )
        parts.append(f"{spec.path} ({device_name(spec.path)}, {free}{speed})")
    return Check(
        "prefix cache tiers",
        "warn" if warn else "ok",
        "; ".join(parts),
        "Plug in or mount the volume, or remove it from YUNSHU_APC_DISK_TIERS."
        if warn
        else "",
    )


def check_disk_budget(models_base: Path, free=None) -> list[Check]:
    """Models + APC SSD cache against the free space of their volumes."""
    from yunshu_engine.apc.cache_report import cache_targets

    free = free or (lambda p: shutil.disk_usage(p).free)
    out = []
    for label, directory, cap in cache_targets():
        probe = directory
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        try:
            avail = free(probe)
        except OSError:
            continue
        if cap and cap > avail:
            out.append(
                Check(
                    f"disk {label} cache",
                    "warn",
                    f"cap {_gib(cap)} > {_gib(avail)} free on {probe}",
                    "Lower the cap (YUNSHU_APC_DISK_GB)"
                    " or move the cache with YUNSHU_APC_DISK_DIR.",
                )
            )
        else:
            out.append(
                Check(
                    f"disk {label} cache",
                    "ok",
                    f"{directory}: {_gib(_dir_bytes(directory)) if directory.exists() else '0'}"
                    f" used (all namespaces), cap {_gib(cap) if cap else 'none'}, "
                    f"{_gib(avail)} free",
                )
            )
    return out


def check_cache_integrity() -> list[Check]:
    """Corrupt / truncated / old-format cache entries and orphaned temp files."""
    from yunshu_engine.apc import cache_gc
    from yunshu_engine.apc.cache_report import cache_targets

    out = []
    for label, directory, cap in cache_targets():
        rep = cache_gc.scan(directory, max_bytes=cap)
        if not rep.findings:
            continue
        out.append(
            Check(
                f"cache {label}",
                "warn",
                f"{directory}: {rep.by_reason()} "
                f"({_gib(sum(f.bytes for f in rep.findings))} reclaimable)",
                "Run `yunshu cache gc --apply`.",
            )
        )
    if not out:
        out.append(Check("cache integrity", "ok", "no damaged or orphaned entries"))
    return out


def check_downloads(base: Path) -> list[Check]:
    """Half-downloaded models in the models directory."""
    from yunshu_engine.model_discovery import scan_models_dir, weights_complete

    if not base.is_dir():
        return []
    out = []
    names = {m["name"] for m in scan_models_dir(base, detect_types=False)}
    candidates = [
        c for c in sorted(base.iterdir()) if c.is_dir() and not c.name.startswith(".")
    ]
    candidates += [
        g
        for c in candidates
        if c.name not in names
        for g in sorted(c.iterdir())
        if g.is_dir() and not g.name.startswith(".")
    ]
    for c in candidates:
        partial = c / ".cache" / "huggingface" / "download"
        if partial.is_dir() and any(partial.rglob("*.incomplete")):
            out.append(
                Check(
                    "download",
                    "warn",
                    f"{c.relative_to(base)}: interrupted download",
                    f"Resume with `yunshu pull {c.relative_to(base)}`.",
                )
            )
            continue
        if (c / "config.json").exists():
            done, reason = weights_complete(c)
            if not done:
                out.append(
                    Check(
                        "download",
                        "warn",
                        f"{c.relative_to(base)}: {reason}",
                        f"Resume with `yunshu pull {c.relative_to(base)}`.",
                    )
                )
    if not out:
        out.append(Check("downloads", "ok", "no half-downloaded models"))
    return out


def check_local_api_storage() -> list[Check]:
    """0.1.5 stores are checked without creating files or exercising inference."""
    roots = {
        "Evals storage": Path(
            settings.get("YUNSHU_EVALS_DIR") or paths.home() / "evals"
        ).expanduser(),
    }
    roots["stored completions"] = Path(
        settings.get("YUNSHU_CHAT_COMPLETIONS_DIR") or paths.home() / "chat_completions"
    ).expanduser()
    out = []

    for name, root in roots.items():
        probe = root
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        writable = probe.is_dir() and os.access(probe, os.W_OK | os.X_OK)
        out.append(
            Check(
                name,
                "ok" if writable else "warn",
                str(root),
                ""
                if writable
                else "Choose a writable storage directory in `yunshu config`.",
            )
        )
    out.append(
        Check(
            "0.1.5 APIs",
            "ok",
            "Evals and stored completions use local JSON stores; Realtime client secrets follow inference auth; Decisions require a compatible model",
        )
    )
    return out


def check_placement(
    models_base: Path,
    apc: Path | None,
    *,
    usage=None,
    device=None,
    reserve_pct: float | None = None,
    reserve_gb: float | None = None,
) -> list[Check]:
    """Where the models and the SSD cache sit: which volume, internal or external, and whether the cache
    volume still has the free-space reserve below which APC writes are dropped (the cache then silently
    stops saving prefixes, so the next long turn re-prefills)."""
    usage = usage or shutil.disk_usage
    device = device or (lambda p: os.stat(p).st_dev)
    reserve_pct = (
        float(settings.get("YUNSHU_CACHE_RESERVE_PCT"))
        if reserve_pct is None
        else reserve_pct
    )
    reserve_gb = (
        float(settings.get("YUNSHU_CACHE_RESERVE_GB"))
        if reserve_gb is None
        else reserve_gb
    )

    def probe(p: Path) -> Path:
        while not p.exists() and p != p.parent:
            p = p.parent
        return p

    try:
        boot = device(Path("/"))
    except OSError:
        boot = None
    out: list[Check] = []
    for label, directory in (("models", models_base), ("prefix cache", apc)):
        if directory is None:
            continue
        p = probe(directory)
        try:
            du = usage(p)
            dev = device(p)
        except OSError:
            continue
        where = (
            "the startup disk"
            if boot is not None and dev == boot
            else "an external volume"
        )
        name = f"placement {label}"
        detail = f"{directory} on {where}, {_gib(du.free)} free of {_gib(du.total)}"
        if label == "prefix cache":
            reserve = max(du.total * reserve_pct / 100.0, reserve_gb * 2**30)
            if du.free <= reserve:
                out.append(
                    Check(
                        name,
                        "warn",
                        f"{detail}: below the {_gib(reserve)} free-space reserve, so cache writes are "
                        "dropped and new prefixes are not saved",
                        "Free space on that volume, point YUNSHU_APC_DISK_DIR at a volume with room, "
                        "or lower YUNSHU_CACHE_RESERVE_GB / YUNSHU_CACHE_RESERVE_PCT.",
                    )
                )
                continue
        elif du.free < 0.05 * du.total:
            out.append(
                Check(
                    name,
                    "warn",
                    f"{detail}: under 5% free, a model download or load can fail",
                    "Free space, or move the models with YUNSHU_MODELS_DIR.",
                )
            )
            continue
        out.append(Check(name, "ok", detail))
    return out
