"""Base-arm result reuse of ``yunshu-verify ab`` (pure Python, no MLX): a base arm's result of one cell is stored under a fingerprint
of (checkpoint, base tree, runtime, device class, cell and its parameters, settings, round) and the next A/B whose base has the same
fingerprint does not run that cell again ("base reused from <run>").

It generalises the reference cache (which keeps whole deterministic captures of round 0) to every cell of the base arm, timing cells
included. A deterministic capture never expires (its key changes with anything that could change it); a timing measurement is valid
for ``TIMING_WINDOW_S`` because the machine drifts (thermals, other tenants), and only a clean (not contended, not paused) job's
result is stored.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from . import paths, refcache

ROOT = paths.KLD_CACHE / "base"
TIMING_WINDOW_S = 24 * 3600.0
OK_STATUS = ("PASS", "N/A")


def cell_key(
    *,
    model_identity: str,
    tree: str,
    device: str,
    runtime: str,
    cell: str,
    params_sha: str,
    settings: dict[str, str],
    rnd: int | None,
) -> str:
    """The fingerprint of one base cell. ``rnd`` is the round of a timing cell (its series position), None for a deterministic one."""
    s = {**settings, "cell": cell, "round": "" if rnd is None else str(rnd)}
    return refcache.key(
        model_identity=model_identity,
        main_sha=tree,
        device=device,
        prompt_set_sha=params_sha,
        settings=s,
        runtime=runtime,
    )


def valid(rec: dict | None, cell: str, timing: bool, now: float, window_s: float) -> bool:
    """A stored record stands in for the cell: same cell, events present, and (timing only) younger than the window."""
    if not rec or rec.get("cell") != cell or not rec.get("events"):
        return False
    return not (timing and now - float(rec.get("created") or 0.0) > window_s)


def base_events(evs: list[dict], cell: str) -> list[dict]:
    """The base arm's cell / metric events of ``cell`` plus its arm events (the engaged mode the comparison reads)."""
    return [
        e
        for e in evs
        if e.get("arm") == "base" and (e.get("t") == "arm" or (e.get("t") in ("cell", "metric") and e.get("cell_id") == cell))
    ]


def storable(events: list[dict], cell: str) -> bool:
    """Every cell event of the base arm passed (a failure or an INFRA is not a reference) and there is at least one."""
    st = [e["status"] for e in events if e.get("t") == "cell" and e.get("cell_id") == cell]
    return bool(st) and all(s in OK_STATUS for s in st)


def age_text(rec: dict, now: float | None = None) -> str:
    h = ((now or time.time()) - float(rec.get("created") or 0.0)) / 3600
    return f"{h:.1f} h old"


def lookup(root: Path, key: str) -> dict[str, Any] | None:
    return refcache.get(root, key)
