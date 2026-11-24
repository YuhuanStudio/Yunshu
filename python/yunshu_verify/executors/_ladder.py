"""What the context-ladder cells (``long_ladder``, ``memory_ladder``) share: the declared window of the served model and
the rung plan (a rung must fit the window; a machine under 48 GiB stops at 32K). The heartbeat lives in ``_heartbeat``."""

from __future__ import annotations

import json
from pathlib import Path

from . import Ctx

SMALL_MACHINE_GIB = 48
SMALL_MACHINE_MAX_RUNG = 32768


def model_window(ctx: Ctx) -> int | None:
    """The declared context window: the catalog's ``max_context``, else the checkpoint's config."""
    entry = ctx.model or {}
    if entry.get("max_context"):
        return int(entry["max_context"])
    d = ctx.vars.get("model_dir")
    if not d:
        return None
    try:
        cfg = json.loads((Path(d) / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    for c in (cfg, cfg.get("text_config") or {}):
        if c.get("max_position_embeddings"):
            return int(c["max_position_embeddings"])
    return None


def plan_rungs(
    rungs: list[int],
    window: int | None,
    total_gib: float | None,
    reserve: int = 0,
):
    """(run, skipped): a rung plus ``reserve`` tokens (reply and template margin) must fit the declared window, and a
    machine under 48 GiB stops at 32K."""
    run, skipped = [], []
    for r in rungs:
        if window is not None and r + reserve > window:
            skipped.append((r, f"above the declared window of {window} tokens"))
        elif (
            total_gib is not None
            and total_gib < SMALL_MACHINE_GIB
            and r > SMALL_MACHINE_MAX_RUNG
        ):
            skipped.append((r, f"above 32K on a {total_gib:.0f} GiB machine"))
        else:
            run.append(r)
    return run, skipped
