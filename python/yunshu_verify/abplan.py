"""Pure planning helpers of ``yunshu-verify ab`` (no I/O beyond the state file): kept apart from ``abrun`` so the stage mixins can
use them without importing the runner."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

from . import ab

# prefix-cache RAM budget of each arm of a resident two-arm speed / conc run (equal on both arms; the auto budget assumes one server alone)
APC_RESIDENT_GB = 12
# two resident copies must fit here (the M5's gpuq budget is about 101 GiB); a larger model alternates one at a time
RESIDENT_MAX_GB = 96.0


# the paired speed worker prints only per finished pair; a 128K cold prefill is silent for many minutes
SPEED_STALL_MIN = 45


DRAFTER_ENV = (
    "YUNSHU_DRAFT",
    "YUNSHU_DRAFT_MODEL",
    "YUNSHU_GEMMA4_ASSISTANT",
    "YUNSHU_GENERIC_HEAD",
    "YUNSHU_NGRAM_DEFAULT",
)


_OFF_VALUES = ("", "0", "off", "false", "no", "none")


def sha(*parts: object, n: int = 12) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(json.dumps(p, sort_keys=True, default=str).encode())
    return h.hexdigest()[:n]


def declared_drafter(entry: dict, env: dict) -> str | None:
    """The drafter the catalog row (``drafter``) or the arm's env declares, or None."""
    if entry.get("drafter"):
        return f"catalog drafter {entry['drafter']!r}"
    for k in DRAFTER_ENV:
        if str(env.get(k, "")).strip().lower() not in _OFF_VALUES:
            return f"{k}={env[k]}"
    return None


def ab_hash(arm: dict) -> str:
    return sha(arm.get("env"), arm.get("proc_env"), arm["tree"])[:10]


def arm_plan(
    stages: list[str],
    rnd: int,
    *,
    spec_off: bool,
    only_cells: list[str] | None = None,
    capture: bool | None = None,
) -> list[dict]:
    """The arms of one round and the cells each runs. Captures (identity, kld, apc) belong to round 0 (``capture``); the speed
    cells to every round. ``only_cells`` narrows a retry or a confirmation round to those cells."""
    capture = rnd == 0 if capture is None else capture
    arms: dict[str, list[str]] = {}
    for s in stages:
        st = ab.STAGES[s]
        if st.get("capture") or s == "apc":
            if not capture:
                continue
        elif not (st.get("timing") or st.get("diagnostic")):
            continue
        for a in st["arms"]:
            if a == "candoff" and not spec_off:
                continue
            arms.setdefault(a, []).extend(
                c for c in st["cells"] if only_cells is None or c in only_cells
            )
    arms = {a: cs for a, cs in arms.items() if cs}
    names: list[str] = [a for a in ("base", "cand") if a in arms]
    if rnd % 2 and len(names) == 2:
        # alternate the order so a drift of the machine does not always favour one arm
        names.reverse()
    names += [a for a in arms if a not in names]
    out = []
    for a in names:
        row: dict[str, Any] = {"name": a, "cells": arms[a]}
        if a == "candoff":
            row["only_if_cand_spec_on"] = True
        out.append(row)
    return out


def read_state(d: Path) -> dict:
    p = d / "state.json"
    return json.loads(p.read_text()) if p.exists() else {}


def job_label(label: str, key: str) -> str:
    """The gpuq label of one A/B job. A long run label keeps a readable head plus a hash of the whole label, so two run labels that
    share their first 30 characters (two models) never collide into 'duplicate active label' (2026-11-28 audit)."""
    short = (
        label
        if len(label) <= 30
        else f"{label[:21]}-{hashlib.sha1(label.encode()).hexdigest()[:8]}"
    )
    return f"ab-{short}-{key}"


def save_state(d: Path, st: dict) -> None:
    st["updated"] = time.time()
    tmp = d / "state.json.tmp"
    tmp.write_text(json.dumps(st, indent=1, sort_keys=True, default=str))
    os.replace(tmp, d / "state.json")


def conc_streams(a) -> tuple[int, ...]:
    """The stream counts of the conc stage: ``--conc-streams 1,2,4,8`` or the gate's default (1 and 2)."""
    from . import pairedspeed as ps

    raw = getattr(a, "conc_streams", None)
    if not raw:
        return ps.CONC_STREAMS
    got = tuple(int(x) for x in str(raw).split(",") if x.strip())
    if not got or any(n < 1 or n > 16 for n in got):
        raise ValueError(
            "--conc-streams is a comma list of stream counts between 1 and 16"
        )
    return got
