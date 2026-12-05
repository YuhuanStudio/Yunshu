"""Run a model's session on the helper Mac through ``scripts/dev/m3run`` and bring its events back.

The session process there prints each event as ``VERIFY-EVENT <json>``; this side parses those lines and appends them
to the local result store, so one store holds every device's results. Everything else the process prints is echoed.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from . import REPO_ROOT
from .runner import Emit
from .session import model_dirs, resolve_model_dir

PREFIX = "VERIFY-EVENT "


# an unlisted checkpoint (a tiny architecture checkpoint) may be synced to the helper only up to this size
MAX_SYNC_GB = 8.0


# Cell kinds that make a timing / memory / device-numerics claim (or run long contexts): they stay on the M5.
M5_ONLY_KINDS = frozenset(
    {
        "speed",
        "memory_ladder",
        "long_ladder",
        "apc_fork_below_tip",
        "soak",
        "round_profile",
        "op_parity",
        "golden",
        "identity",
        "quality_eval",
        "needle",
    }
)


def lane_choice(
    entry: dict, cells, timing: bool = False, record_golden: bool = False
) -> tuple[str, str]:
    """(lane, why) for a session job: the helper Mac (``m3``) only when the catalog row is on the helper allowlist
    (``devices`` has m3) and no selected cell makes a timing, memory, golden or long-context claim; everything else, M5."""
    if "m3" not in entry.get("devices", ()):
        return "m5", "model not on the M3 allowlist"
    if timing or record_golden:
        return "m5", "timing / golden recording requested"
    claims = sorted({c.id for c in cells if c.timing or c.kind in M5_ONLY_KINDS})
    if claims:
        return "m5", "cells that claim timing / memory / device numerics: " + ", ".join(
            claims[:4]
        ) + ("..." if len(claims) > 4 else "")
    return "m3", "allowlisted model, correctness-only cells"


def dir_gb(path: Path) -> float:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e9


def preflight(entry: dict, local_models_dir: str | None) -> Path:
    """The local checkpoint directory the helper run will sync, or ``ValueError`` saying why the run cannot start (a clear error at submit, never
    INFRA after queueing): not an m3 catalog row (the catalog's ``devices`` is the helper allowlist, the lead adds to it), the checkpoint is not
    on this machine, or a tiny checkpoint over the sync size cap."""
    if "m3" not in entry.get("devices", ()):
        raise ValueError(
            f"{entry['id']}: not on the helper allowlist (catalog devices {entry.get('devices')})"
        )
    try:
        path = resolve_model_dir(entry, model_dirs(local_models_dir))
    except FileNotFoundError as exc:
        hint = (
            f"; build it with `python -m yunshu_verify.tinyckpt build {Path(entry['dir']).name}`"
            if "tiny" in entry.get("traits", ())
            else ""
        )
        raise ValueError(
            f"{entry['id']}: checkpoint not available to sync to the helper: {exc}{hint}"
        ) from exc
    if "tiny" in entry.get("traits", ()) and (gb := dir_gb(path)) > MAX_SYNC_GB:
        raise ValueError(
            f"{entry['id']}: {path} is {gb:.1f} GB, over the {MAX_SYNC_GB:g} GB cap for syncing an unlisted tiny checkpoint"
        )
    return path


def session_command(
    entry: dict,
    run_id: str,
    tier: str | None,
    only: list[str],
    local_models_dir: str | None,
    no_lock: bool = False,
    cost: int | None = None,
) -> list[str]:
    """The m3run command line: the model directory is synced once and the session runs from this exact tree."""
    cmd = [str(REPO_ROOT / "scripts/dev/m3run"), *(["--no-lock"] if no_lock else []),
           "--model-at", entry["dir"], str(resolve_model_dir(entry, model_dirs(local_models_dir))), "--",
           "python", "-m", "yunshu_verify", "session", "--model", entry["id"], "--run-id", run_id]  # fmt: skip
    if tier:
        cmd += ["--tier", tier]
    for g in only:
        cmd += ["--only", g]
    if cost is not None:
        cmd += ["--cost", str(cost)]
    return cmd


def parse_line(line: str) -> dict | None:
    if not line.startswith(PREFIX):
        return None
    try:
        ev = json.loads(line[len(PREFIX) :])
    except json.JSONDecodeError:
        return None
    return ev if isinstance(ev, dict) and "t" in ev else None


def run_on_m3(
    entry: dict,
    run_id: str,
    tier: str | None,
    only: list[str],
    emit: Emit,
    local_models_dir: str | None = None,
    no_lock: bool = False,
    cost: int | None = None,
) -> int:
    proc = subprocess.Popen(
        session_command(entry, run_id, tier, only, local_models_dir, no_lock, cost),
        cwd=REPO_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        ev = parse_line(line)
        if ev is None:
            print(line, end="", flush=True)
        else:
            emit(ev)
    return proc.wait()
