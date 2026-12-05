"""ResultStore: append events to a run's JSONL file and keep the sqlite index in step (one write path)."""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

from .. import paths
from . import coverage_sets
from .schema import EVENTS, INDEXES, JSON_COLUMNS, SCHEMA_VERSION, STATUSES, TABLES

DEFAULT_ROOT = str(paths.RESULTS)
ROOT_ENV = "YUNSHU_VERIFY_RESULTS"


def default_root() -> Path:
    return Path(os.environ.get(ROOT_ENV) or DEFAULT_ROOT)


class ResultStore:
    def __init__(self, root: Path | str | None = None):
        self.root = Path(root) if root else default_root()
        (self.root / "runs").mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.root / "index.sqlite")
        self.db.execute("PRAGMA journal_mode=WAL")
        self._create()

    def _create(self) -> None:
        for name, cols in TABLES.items():
            self.db.execute(f"CREATE TABLE IF NOT EXISTS {name} ({cols})")
        for stmt in INDEXES:
            self.db.execute(stmt)
        self.db.execute(
            "INSERT OR IGNORE INTO meta VALUES ('schema_version', ?)",
            (str(SCHEMA_VERSION),),
        )
        self._migrate_coverage()
        self.db.commit()

    def _migrate_coverage(self) -> None:
        """A store from before coverage sets holds one row per manifest item per run: fold them (one exclusive transaction,
        flag set in the same commit), then VACUUM to return the space. VACUUM is separate and idempotent: a locked database
        leaves ``coverage_vacuum`` pending for the next open instead of failing the constructor or losing the vacuum."""
        self.db.commit()
        if not self.db.execute(
            "SELECT 1 FROM meta WHERE key='coverage_layout'"
        ).fetchone():
            try:
                self.db.execute("BEGIN IMMEDIATE")
            except sqlite3.OperationalError:
                # another writer is migrating (or holds the db): the next open retries; readers fall back to coverage rows
                return
            try:
                if not self.db.execute(
                    "SELECT 1 FROM meta WHERE key='coverage_layout'"
                ).fetchone():
                    removed = coverage_sets.compress_legacy(self.db)
                    self.db.execute(
                        "INSERT OR REPLACE INTO meta VALUES ('coverage_layout', 'sets')"
                    )
                    if removed:
                        self.db.execute(
                            "INSERT OR REPLACE INTO meta VALUES ('coverage_vacuum', 'pending')"
                        )
                self.db.commit()
            except BaseException:
                self.db.rollback()
                raise
        if self.db.execute("SELECT 1 FROM meta WHERE key='coverage_vacuum'").fetchone():
            try:
                self._vacuum()
            except sqlite3.OperationalError:
                return  # still pending
            self.db.execute("DELETE FROM meta WHERE key='coverage_vacuum'")
            self.db.commit()

    def _vacuum(self) -> None:
        self.db.execute("VACUUM")

    def _ingest(self, event: dict) -> None:
        if event["t"] == "coverage_defaults":
            coverage_sets.load_set(self.db, self.root, event["set_id"])
        table, cols = EVENTS[event["t"]]
        vals = []
        for c in cols:
            v = event.get(c)
            if c in JSON_COLUMNS and v is not None and not isinstance(v, str):
                v = json.dumps(v, sort_keys=True)
            vals.append(v)
        self.db.execute(
            f"INSERT OR REPLACE INTO {table} ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
            vals,
        )

    def append(self, run_id: str, event: dict) -> None:
        if event.get("t") not in EVENTS:
            raise ValueError(f"unknown event type {event.get('t')!r}")
        if event["t"] == "cell" and event.get("status") not in STATUSES:
            raise ValueError(
                f"unknown cell status {event.get('status')!r}"
            )  # checked before anything is written
        if event["t"] == "coverage_defaults" and "items" in event:
            # the run's event keeps the set's id; the items live once under their hash
            event = {
                "t": event["t"],
                "run_id": event["run_id"],
                "set_id": coverage_sets.write_set(self.root, event["items"]),
            }
        d = self.root / "runs" / run_id
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "events.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(event, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self._ingest(event)
        self.db.commit()

    def reindex(self) -> int:
        """Rebuild every table from the event files; returns the number of events read.

        All events are read and every coverage set they reference is checked before anything is touched; a missing
        ``coverage_sets/<id>.json`` raises ``FileNotFoundError`` with the index unchanged. The rebuild is then one
        transaction, rolled back on any error."""
        events = []
        for f in sorted((self.root / "runs").glob("*/events.jsonl")):
            for line in f.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    events.append(json.loads(line))
        missing = sorted(
            {
                e["set_id"]
                for e in events
                if e["t"] == "coverage_defaults"
                and not coverage_sets.set_file(self.root, e["set_id"]).exists()
            }
        )
        if missing:
            raise FileNotFoundError(
                f"reindex refused, index unchanged: coverage_sets/ is missing {', '.join(missing)} (restore the files; they are not rebuildable from events.jsonl)"
            )
        try:
            for name in TABLES:
                if name != "meta":
                    self.db.execute(f"DELETE FROM {name}")
            for e in events:
                self._ingest(e)
            # per-item coverage events of runs written before coverage sets
            coverage_sets.compress_legacy(self.db)
            self.db.commit()
        except BaseException:
            self.db.rollback()
            raise
        return len(events)

    def backfill(self, repo: Path | None = None) -> dict[str, int]:
        """Fill the normalized A/B and refequiv tables from the verdict files already on disk (idempotent)."""
        from . import runs

        return runs.backfill(self.db, self.root, repo)

    def close(self) -> None:
        self.db.close()
