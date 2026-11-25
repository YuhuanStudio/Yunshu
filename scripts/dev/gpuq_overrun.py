"""Memory overrun handling of the GPU queue (VERIFY2 b54, incident 11-25: a job declared 100 GB, peaked at 118.9 GB and
pushed the machine to 15.3/16 GB swap).

1. A job whose measured peak exceeds its declaration is stamped ``overrun_gb`` (the peak) in its record; status shows it.
2. Later submissions of the same label family are planned with max(declared, last overrun peak + 5%); submit prints the raise.
3. A running job whose footprint exceeds declared + 15% while the machine swaps is paused (SIGSTOP, never killed) for
   OVERRUN_HOLD_S and flagged loudly (``overrun_flag``) in status; a job that cannot be paused (serving_ok / cpu-only) is only flagged.
"""

from __future__ import annotations

import os
import re
import subprocess

OVERRUN_MARGIN = 1.05  # planning headroom over the last measured overrun peak
OVERRUN_PAUSE_FACTOR = 1.15  # footprint over declared * this, while swapping, pauses the job
OVERRUN_SWAP_MB = float(os.environ.get("GPUQ_OVERRUN_SWAP_MB", 1024))
OVERRUN_HOLD_S = float(os.environ.get("GPUQ_OVERRUN_HOLD_S", 300))
OVERRUN_WINDOW_S = 30 * 24 * 3600


def host_swap_used_mb() -> float | None:
    """macOS swap in use (MB) from ``sysctl vm.swapusage``; None when unreadable."""
    try:
        out = subprocess.run(
            ["sysctl", "-n", "vm.swapusage"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout
        m = re.search(r"used = ([\d.]+)([MG])", out)
        return float(m.group(1)) * (1024 if m.group(2) == "G" else 1) if m else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def overrun_of(job: dict) -> float:
    """Peak (GB) by which the job exceeded its declaration, 0 when it did not."""
    peak, decl = float(job.get("peak_gb") or 0.0), float(job.get("mem_gb") or 0.0)
    return peak if decl > 0 and peak > decl else 0.0


def planned_floor(job: dict, jobs: list[dict], now: float, family) -> float:
    """Last overrun peak * 1.05 of a finished/running job of the same label family (0 = none)."""
    fam = family(job)
    if not fam:
        return 0.0
    best_t, best = -1e18, 0.0
    for j in jobs:
        gb = float(j.get("overrun_gb") or 0.0)
        t = j.get("ended", j.get("started", 0.0))
        if gb and family(j) == fam and now - t < OVERRUN_WINDOW_S and t > best_t:
            best_t, best = t, gb
    return round(best * OVERRUN_MARGIN, 1)


def stamp(job: dict, patch) -> bool:
    """Record the overrun in the job record (once per new peak). ``patch(**fields)`` persists it."""
    gb = overrun_of(job)
    if gb and gb > float(job.get("overrun_gb") or 0.0):
        job["overrun_gb"] = gb
        patch(overrun_gb=gb)
        return True
    return False


def should_pause(job: dict, footprint_gb: float | None, swap_mb: float | None) -> bool:
    decl = float(job.get("mem_gb") or 0.0)
    if decl <= 0 or footprint_gb is None or swap_mb is None:
        return False  # unknown evidence never pauses
    return footprint_gb > decl * OVERRUN_PAUSE_FACTOR and swap_mb > OVERRUN_SWAP_MB


def watch(job: dict, patch, pauser, footprint_gb, now: float, swap_mb=None) -> str | None:
    """One poll. Returns 'paused' / 'flagged' / None. Never kills."""
    stamp(job, patch)
    if swap_mb is None:
        swap_mb = host_swap_used_mb() if overrun_of(job) else None
    if pauser is not None and getattr(pauser, "paused", False) and job.get("pause_reason") == "overrun":
        if now >= float(job.get("overrun_hold_until") or 0.0):
            pauser.resume(now)
            job["overrun_paused_gb"] = footprint_gb or job.get("overrun_paused_gb")
            patch(overrun_paused_gb=job["overrun_paused_gb"])
        return None
    if not should_pause(job, footprint_gb, swap_mb):
        return None
    # after a hold, re-pause only when the footprint grew another 10% beyond what paused it
    if footprint_gb < float(job.get("overrun_paused_gb") or 0.0) * 1.1:
        return None
    flag = (
        f"OVERRUN {footprint_gb:.1f}G > declared {float(job['mem_gb']):g}G x{OVERRUN_PAUSE_FACTOR} "
        f"while host swap {swap_mb:.0f}MB"
    )
    job["overrun_flag"] = flag
    patch(overrun_flag=flag)
    if pauser is None or job.get("serving_ok"):
        return "flagged"
    job["overrun_hold_until"] = now + OVERRUN_HOLD_S
    patch(overrun_hold_until=job["overrun_hold_until"])
    pauser.pause(now, "overrun")
    return "paused"
