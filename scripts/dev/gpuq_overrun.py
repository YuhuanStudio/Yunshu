"""Memory overrun handling of the GPU queue (VERIFY2 b54, incident 11-25: a job declared 100 GB, peaked at 118.9 GB and
pushed the machine to 15.3/16 GB swap).

1. A job whose measured peak exceeds its declaration is stamped ``overrun_gb`` (the peak) in its record; status shows it.
2. Later submissions of the same workload (gpuq_policy._workload) are planned with max(declared, last overrun peak + 5%),
   capped at the machine budget; submit prints the raise and keeps the request in ``mem_requested_gb``.
3. A running job whose footprint exceeds declared + 15% while the machine swaps is flagged loudly (``overrun_flag``) in
   status. It is never paused or killed: SIGSTOP keeps its memory resident (no relief) and turned timed verify cells
   into INFRA failures (11-25, v5-longtrend-27b).
"""

from __future__ import annotations

import os
import re
import subprocess

OVERRUN_MARGIN = 1.05  # planning headroom over the last measured overrun peak
OVERRUN_FLAG_FACTOR = 1.15  # footprint over declared * this, while swapping, is flagged
OVERRUN_SWAP_MB = float(os.environ.get("GPUQ_OVERRUN_SWAP_MB", 1024))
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


_HW: dict[str, float] = {}


def _sysctl_num(name: str) -> float:
    """A numeric sysctl, cached for the life of the process (the machine does not change); 0 when unreadable."""
    if name not in _HW:
        try:
            _HW[name] = float(
                subprocess.run(
                    ["sysctl", "-n", name],
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=5,
                ).stdout
            )
        except (OSError, subprocess.SubprocessError, ValueError):
            _HW[name] = 0.0
    return _HW[name]


ADMIT_SHARE = 0.9  # of (RAM - production reserve): the most a job is ever planned at, so idle free memory can still admit it


def budget_gb(reserve_gb: float) -> float:
    """The most a planned raise may reach (GB, 1e9 like ``free_memory_gb``): the GPU wired limit (``iogpu.wired_limit_mb`` when set) and 90% of
    RAM minus the production reserve. ``mem_blocked`` admits only when free - need >= reserve, so a number at RAM - reserve could never be admitted."""
    total = _sysctl_num("hw.memsize") / 1e9
    if total <= 0:
        return float("inf")  # unknown machine: no cap rather than a wrong one
    caps = [max(0.0, total - reserve_gb) * ADMIT_SHARE]
    if (wired := _sysctl_num("iogpu.wired_limit_mb")) > 0:
        caps.append(wired * 1048576 / 1e9)
    return min(caps)


def declared_of(job: dict) -> float:
    """What the submitter asked for (the baseline of an overrun); ``mem_gb`` may have been raised at submit."""
    return float(job.get("mem_requested_gb") or job.get("mem_gb") or 0.0)


def overrun_of(job: dict) -> float:
    """Peak (GB) by which the job exceeded what its submitter declared, 0 when it did not."""
    peak, decl = float(job.get("peak_gb") or 0.0), declared_of(job)
    return peak if decl > 0 and peak > decl else 0.0


def stamp(job: dict, patch) -> bool:
    """Record the overrun in the job record (once per new peak). ``patch(**fields)`` persists it."""
    gb = overrun_of(job)
    if gb and gb > float(job.get("overrun_gb") or 0.0):
        job["overrun_gb"] = gb
        patch(overrun_gb=gb)
        return True
    return False


def should_flag(job: dict, footprint_gb: float | None, swap_mb: float | None) -> bool:
    decl = declared_of(job)
    if decl <= 0 or footprint_gb is None or swap_mb is None:
        return False  # unknown evidence never flags
    return footprint_gb > decl * OVERRUN_FLAG_FACTOR and swap_mb > OVERRUN_SWAP_MB


def watch(job: dict, patch, footprint_gb, now: float, swap_mb=None) -> str | None:
    """One poll. Returns 'flagged' / None. Never pauses or kills."""
    stamp(job, patch)
    if swap_mb is None:
        swap_mb = host_swap_used_mb() if overrun_of(job) else None
    if not should_flag(job, footprint_gb, swap_mb):
        return None
    flag = (
        f"OVERRUN {footprint_gb:.1f}G > declared {declared_of(job):g}G x{OVERRUN_FLAG_FACTOR} "
        f"while host swap {swap_mb:.0f}MB"
    )
    job["overrun_flag"] = flag
    patch(overrun_flag=flag)
    return "flagged"
