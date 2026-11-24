"""Host swap and available memory, sampled before each cell; swap above the limit stops the session as INFRA (M27).

A cell that runs while the machine is swapping measures the swap, not the engine, and a swapping host can hang (11-20 FN APC A/B, job swap
12 GB). ``sample`` reads ``sysctl vm.swapusage`` and ``vm_stat``; ``check`` returns the reason a cell must not run, or None.
"""

from __future__ import annotations

import contextlib
import re
import subprocess
import time

SWAP_LIMIT_GB = 8.0  # coordinator 11-20: stop the cell as INFRA above this host swap ... while the host is under pressure now
AVAIL_MIN_GB = 16.0  # ... pressure = available memory below this, or pages swapped out since the previous sample (macOS keeps swap used long after the pressure is gone: 56 GB used with 27 GB available was an idle-ish host)


def _run(cmd: list[str]) -> str:
    return subprocess.run(
        cmd, capture_output=True, text=True, timeout=5, check=True
    ).stdout


def parse_swap_gb(text: str) -> float:
    """``vm.swapusage: total = 4096.00M  used = 1234.50M  free = ...`` -> used in GB (M, G or K units)."""
    m = re.search(r"used\s*=\s*([\d.]+)([KMG])", text)
    if not m:
        raise ValueError(f"no swap 'used' in {text[:80]!r}")
    return float(m.group(1)) * {"K": 1 / 1e6, "M": 1 / 1e3, "G": 1.0}[m.group(2)]


def parse_available_gb(text: str) -> float:
    """vm_stat output -> free + inactive + speculative + purgeable pages in GB."""
    page, pages = 16384, 0
    for line in text.splitlines():
        if "page size of" in line:
            page = int(line.split("page size of")[1].split()[0])
        for k in (
            "Pages free",
            "Pages inactive",
            "Pages speculative",
            "Pages purgeable",
        ):
            if line.startswith(k):
                pages += int(line.split(":")[1].strip().rstrip("."))
    return pages * page / 1e9


def parse_swapouts(text: str) -> int:
    for line in text.splitlines():
        if line.startswith("Swapouts"):
            return int(line.split(":")[1].strip().rstrip("."))
    raise ValueError("no Swapouts line in vm_stat")


def sample(run=_run) -> dict:
    """``{t, swap_gb, avail_gb}``; a value that cannot be read is None (reported, never a pass by itself)."""
    out: dict = {
        "t": round(time.time(), 1),
        "swap_gb": None,
        "avail_gb": None,
        "swapouts": None,
    }
    for key, cmd, parse in (
        ("swap_gb", ["sysctl", "vm.swapusage"], parse_swap_gb),
        ("avail_gb", ["vm_stat"], parse_available_gb),
        ("swapouts", ["vm_stat"], parse_swapouts),
    ):
        with contextlib.suppress(Exception):  # unreadable stays None
            out[key] = round(parse(run(cmd)), 2)
    return out


def check(
    s: dict,
    prev: dict | None = None,
    limit_gb: float = SWAP_LIMIT_GB,
    baseline: dict | None = None,
) -> str | None:
    """The reason a cell must not run: swap this run added above the limit while the host is under pressure NOW (low available memory, or
    pages swapped out since ``prev``). ``baseline`` is the host's first sample of the session: swap another job already holds (a shared M3)
    or an earlier burst left allocated is recorded, not a stop; only growth since the baseline counts."""
    swap = s.get("swap_gb")
    if swap is None:
        return None
    base = (baseline or {}).get("swap_gb")
    if base is not None:
        swap = swap - base
    if swap <= limit_gb:
        return None
    avail = s.get("avail_gb")
    grew = (
        prev is not None
        and None not in (s.get("swapouts"), prev.get("swapouts"))
        and s["swapouts"] > prev["swapouts"]
    )
    if (avail is not None and avail < AVAIL_MIN_GB) or grew:
        return f"host swap grew {swap:.1f} GB > {limit_gb:g} GB since the run started and the host is swapping now (available {avail} GB{', pages swapped out since the last sample' if grew else ''}): the cell would measure swapping, not the engine"
    return None
