"""Result store schema. Results only: no server logs or raw captures are kept (summaries and hashes are).

Layout under the store root::

    runs/<run_id>/events.jsonl     append-only source of truth, one JSON object per line
    index.sqlite                   derived; `ResultStore.reindex()` rebuilds it from the event files

An event is ``{"t": <type>, ...fields}``; the types below are the only ones. Statuses are the verdict vocabulary.
"""

from __future__ import annotations

SCHEMA_VERSION = 1

STATUSES = ("PASS", "FAIL", "INFRA", "INCONCLUSIVE", "NOT_RUN", "N/A", "EXCLUDED")

TABLES = {
    "runs": (
        "run_id TEXT PRIMARY KEY, commit_sha TEXT, branch TEXT, tier TEXT, device TEXT, "
        "started REAL, ended REAL, verdict TEXT, gpu_s REAL, wall_s REAL, dirty INTEGER"
    ),
    "sessions": (
        "session_id TEXT PRIMARY KEY, run_id TEXT, model TEXT, cfg_hash TEXT, load_s REAL, loads INTEGER, "
        "reloads INTEGER, gpu_s REAL, status TEXT"
    ),
    "cells": (
        "run_id TEXT, cell_id TEXT, session_id TEXT, model TEXT, variant TEXT, status TEXT, wall_s REAL, "
        "gpu_s REAL, probes_json TEXT, reasons TEXT, PRIMARY KEY (run_id, cell_id, model, variant)"
    ),
    "metrics": (
        "run_id TEXT, cell_id TEXT, name TEXT, value REAL, unit TEXT, n INTEGER, noise REAL, ctx INTEGER, "
        "kind TEXT"
    ),
    # Only the rows that differ from the run's manifest defaults (a measured or N/A item); an item without a row has its default
    # status from the run's coverage set (NOT_RUN, or EXCLUDED for an excluded item): 2.1M of 2.16M rows were defaults.
    "coverage": "run_id TEXT, item_id TEXT, status TEXT, cell_ids TEXT, PRIMARY KEY (run_id, item_id)",
    "coverage_runs": "run_id TEXT PRIMARY KEY, set_id TEXT",
    "coverage_set_items": "set_id TEXT, item_id TEXT, status TEXT, cell_ids TEXT, PRIMARY KEY (set_id, item_id)",
    "baselines": (
        "cell_id TEXT, metric TEXT, device TEXT, model TEXT, median REAL, mad REAL, n INTEGER, "
        "since_commit TEXT, PRIMARY KEY (cell_id, metric, device, model)"
    ),
    "meta": "key TEXT PRIMARY KEY, value TEXT",
}

# Every lookup the console and the CLI make is by run, or by cell and metric: without these each one scans the whole table.
INDEXES = (
    "CREATE INDEX IF NOT EXISTS metrics_by_run ON metrics (run_id, cell_id)",
    "CREATE INDEX IF NOT EXISTS metrics_by_cell ON metrics (cell_id, name)",
    "CREATE INDEX IF NOT EXISTS sessions_by_run ON sessions (run_id)",
    "CREATE INDEX IF NOT EXISTS runs_by_started ON runs (started)",
)

# event type -> (table, columns taken from the event; missing keys become NULL)
EVENTS = {
    "run": (
        "runs",
        (
            "run_id",
            "commit_sha",
            "branch",
            "tier",
            "device",
            "started",
            "ended",
            "verdict",
            "gpu_s",
            "wall_s",
            "dirty",
        ),
    ),
    "session": (
        "sessions",
        (
            "session_id",
            "run_id",
            "model",
            "cfg_hash",
            "load_s",
            "loads",
            "reloads",
            "gpu_s",
            "status",
        ),
    ),
    "cell": (
        "cells",
        (
            "run_id",
            "cell_id",
            "session_id",
            "model",
            "variant",
            "status",
            "wall_s",
            "gpu_s",
            "probes_json",
            "reasons",
        ),
    ),
    "metric": (
        "metrics",
        ("run_id", "cell_id", "name", "value", "unit", "n", "noise", "ctx", "kind"),
    ),
    "coverage": ("coverage", ("run_id", "item_id", "status", "cell_ids")),
    "coverage_defaults": ("coverage_runs", ("run_id", "set_id")),
    "baseline": (
        "baselines",
        ("cell_id", "metric", "device", "model", "median", "mad", "n", "since_commit"),
    ),
}

# Statuses an item has when no cell of the run covered it; a coverage row with one of these is redundant with the run's coverage set.
DEFAULT_STATUSES = ("NOT_RUN", "EXCLUDED")

# Keys whose value is stored as JSON text when it is not already a string.
JSON_COLUMNS = ("probes_json", "reasons", "cell_ids")
