"""The nightly tier's rotation and its regression report.

Rotation: a catalog model with `nightly_days` runs only on those weekdays; a model without the field runs every night it is
`nightly = true`. The report compares each model's latest nightly run with the one before it, in the result store.
"""

from __future__ import annotations

import datetime
import subprocess

from . import REPO_ROOT
from .sources.models import NIGHTLY_DAYS
from .store import ResultStore

DAY_CHOICES = ("all", "auto", *NIGHTLY_DAYS)
REGRESSED = (
    "FAIL",
    "INFRA",
)  # a PASS cell that now reads one of these is a new regression
GREEN_NOW = ("PASS", "N/A", "EXCLUDED")


def day_tag(day: str, today: datetime.date | None = None) -> str | None:
    """The weekday tag a `--day` value selects; None means every night (`all`)."""
    if day == "all":
        return None
    if day == "auto":
        return NIGHTLY_DAYS[(today or datetime.date.today()).weekday()]
    if day not in NIGHTLY_DAYS:
        raise ValueError(f"--day must be one of {DAY_CHOICES}, not {day!r}")
    return day


def select_models(
    rows: list[dict], day: str, today: datetime.date | None = None
) -> list[dict]:
    """The catalog rows a night runs: those tagged for the day, plus every row with no `nightly_days`."""
    tag = day_tag(day, today)
    return [
        r
        for r in rows
        if tag is None or "nightly_days" not in r or tag in r["nightly_days"]
    ]


def _runs_by_model(store: ResultStore) -> dict[str, list[dict]]:
    """Finished nightly runs per model, newest first; each run carries its cell statuses keyed by (cell, variant)."""
    runs = store.db.execute(
        "SELECT run_id, commit_sha, started FROM runs WHERE tier = 'nightly' AND verdict IS NOT NULL ORDER BY started DESC"
    ).fetchall()
    by_model: dict[str, list[dict]] = {}
    for run_id, sha, started in runs:
        cells = store.db.execute(
            "SELECT model, cell_id, variant, status FROM cells WHERE run_id = ?",
            (run_id,),
        ).fetchall()
        per_model: dict[str, dict] = {}
        for model, cell_id, variant, status in cells:
            per_model.setdefault(model, {})[(cell_id, variant)] = status
        for model, statuses in per_model.items():
            by_model.setdefault(model, []).append(
                {
                    "run_id": run_id,
                    "sha": sha or "unknown",
                    "started": started,
                    "cells": statuses,
                }
            )
    return by_model


def _commits(old: str, new: str) -> list[str]:
    if old == new or "unknown" in (old, new):
        return []
    out = subprocess.run(
        ["git", "log", "--oneline", f"{old}..{new}"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    if out.returncode != 0:
        return [
            f"(git cannot list {old[:8]}..{new[:8]}: {out.stderr.strip() or 'no such commit'})"
        ]
    return out.stdout.splitlines()[:40]


def report(store: ResultStore) -> int:
    """Print the per-cell changes of each nightly model against its previous nightly run; exit 1 on a regression.

    Exit 1 as well when the store holds no finished nightly run (NOT_RUN): nothing measured is not a pass.
    """
    by_model = _runs_by_model(store)
    if not by_model:
        print("NOT_RUN: the result store holds no finished nightly run")
        return 1
    regressions = 0
    for model in sorted(by_model):
        runs = by_model[model]
        cur = runs[0]
        print(f"{model}: latest {cur['run_id']} @ {cur['sha'][:8]}")
        if len(runs) < 2:
            print("  first nightly run in the store; nothing to compare")
            continue
        prev = runs[1]
        print(f"  against {prev['run_id']} @ {prev['sha'][:8]}")
        for line in _commits(prev["sha"], cur["sha"]):
            print(f"    commits {line}")
        for key in sorted(prev["cells"]):
            before = prev["cells"][key]
            if before != "PASS":
                continue
            now = cur["cells"].get(key, "MISSING")
            if now in REGRESSED:
                regressions += 1
                print(f"  REGRESSION {key[0]}[{key[1]}]: PASS -> {now}")
            elif now not in GREEN_NOW:
                print(
                    f"  weakened {key[0]}[{key[1]}]: PASS -> {now} (not a regression; reported)"
                )
    print(f"{regressions} regression(s) across {len(by_model)} model(s)")
    return 1 if regressions else 0
