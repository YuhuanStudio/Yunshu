"""Shared helpers of test_fullcmp_audit.py (moved to tests/support so other test modules do not import a test module)."""

from __future__ import annotations

from pathlib import Path

from tests.support.harness_path import use_harness

use_harness()

import fullcmp_audit as fa  # noqa: E402


def quiet_record(total=0.5, holders=(), limit=150.0, single=20.0):
    """A quiet_pre / quiet_post snapshot as fullcmp_quiet.check() records it (`limit` = total)."""
    hs = [dict(h) for h in holders]
    violators = [
        h
        for h in hs
        if h["pct"] >= single
        and h["name"] not in ("WindowServer", "kernel_task", "mds_stores")
    ]
    return {
        "ok": total < limit and not violators,
        "max_single_pct": single,
        "max_total_pct": limit,
        "total_foreign_pct": total,
        "holders": hs,
        "violators": violators,
        "top": [],
        "load_avg": {"start": 2.0, "end": 2.0, "mean": 2.0},
        "window_s": 10.0,
        "samples": 11,
        "at": 1.0,
    }


def _fake_run(files):
    return fa.Run(manifest={}, files=files, missing=[], extra=[], parse_errors=[])


def _qcell(cell, rep, pre, post, rows=()):
    head = {"part": "session", "quiet_pre": pre, "quiet_post": post}
    return fa.CellFile({"cell": cell}, rep, Path("x"), head, list(rows))
