"""Run a model's session on the helper Mac through ``scripts/dev/m3run`` and bring its events back.

The session process there prints each event as ``VERIFY-EVENT <json>``; this side parses those lines and appends them
to the local result store, so one store holds every device's results. Everything else the process prints is echoed.
"""

from __future__ import annotations

import json
import subprocess

from . import REPO_ROOT
from .runner import Emit
from .session import model_dirs, resolve_model_dir

PREFIX = "VERIFY-EVENT "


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
           "--model", str(resolve_model_dir(entry, model_dirs(local_models_dir))), "--",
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
